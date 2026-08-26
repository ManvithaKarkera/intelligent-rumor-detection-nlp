# -*- coding: utf-8 -*-
import spaces
import os, re, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    BertModel,
)
from huggingface_hub import snapshot_download
from lime.lime_text import LimeTextExplainer
import gradio as gr

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Non-Rumor", "Rumor"]
HF_REPO_ID  = "ManvithaKarkera/rumor-detection-models"

# Download models
print("Downloading models...")
model_dir = snapshot_download(repo_id=HF_REPO_ID, repo_type="model")
print(f"Models at: {model_dir}")

# Model architectures
class ImageOnlyRumorDetector(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        resnet = models.resnet50(weights=None)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.image_proj    = nn.Linear(2048, 256)
        self.classifier    = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, num_classes)
        )
    def forward(self, image):
        f = self.image_encoder(image).view(image.size(0), -1)
        return self.classifier(self.image_proj(f))

class MultimodalRumorDetector(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")
        self.text_proj    = nn.Linear(768, 256)
        resnet = models.resnet50(weights=None)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.image_proj    = nn.Linear(2048, 256)
        self.classifier    = nn.Sequential(
            nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
    def forward(self, input_ids, attention_mask, image):
        cls   = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        tf    = self.text_proj(cls)
        imf   = self.image_proj(self.image_encoder(image).view(image.size(0), -1))
        fused = torch.cat([tf, imf, tf * imf], dim=-1)
        return self.classifier(fused)

# Image transform
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load all models
text_model_loaded  = False
multi_model_loaded = False
image_model_loaded = False
mm_model_loaded    = False

try:
    rumor_tokenizer = BertTokenizerFast.from_pretrained(os.path.join(model_dir, "rumor_model"))
    rumor_model     = BertForSequenceClassification.from_pretrained(os.path.join(model_dir, "rumor_model")).to(DEVICE).eval()
    text_model_loaded = True
    print("English BERT loaded OK")
except Exception as e:
    print(f"English BERT failed: {e}")

try:
    multi_tokenizer = BertTokenizerFast.from_pretrained(os.path.join(model_dir, "rumor_model_multilingual"))
    multi_model     = BertForSequenceClassification.from_pretrained(os.path.join(model_dir, "rumor_model_multilingual")).to(DEVICE).eval()
    multi_model_loaded = True
    print("mBERT loaded OK")
except Exception as e:
    print(f"mBERT failed: {e}")

try:
    image_model = ImageOnlyRumorDetector()
    image_model.load_state_dict(torch.load(
        os.path.join(model_dir, "multimodal_artifacts", "best_image_only.pth"),
        map_location=DEVICE
    ))
    image_model.to(DEVICE).eval()
    image_model_loaded = True
    print("Image model loaded OK")
except Exception as e:
    print(f"Image model failed: {e}")

try:
    mm_model = MultimodalRumorDetector()
    mm_model.load_state_dict(torch.load(
        os.path.join(model_dir, "multimodal_artifacts", "best_multimodal_model.pth"),
        map_location=DEVICE
    ))
    mm_model.to(DEVICE).eval()
    mm_model_loaded = True
    print("Multimodal model loaded OK")
except Exception as e:
    print(f"Multimodal model failed: {e}")

# Helpers
INDIC = re.compile(
    "[\u0900-\u097F\u0980-\u09FF\u0A00-\u0A7F\u0A80-\u0AFF"
    "\u0B00-\u0B7F\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF\u0D00-\u0D7F]"
)
def is_indic(text): return bool(INDIC.search(text))

def to_pil_rgb(img):
    if isinstance(img, Image.Image): return img.convert("RGB")
    arr = np.array(img)
    if arr.ndim == 2: arr = np.stack([arr]*3, axis=-1)
    if arr.shape[-1] == 4: arr = arr[:,:,:3]
    return Image.fromarray(arr.astype("uint8"), "RGB")

def predict_text_proba(texts):
    enc = rumor_tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return F.softmax(rumor_model(**enc).logits, dim=1).cpu().numpy()

def predict_multi_proba(texts):
    enc = multi_tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return F.softmax(multi_model(**enc).logits, dim=1).cpu().numpy()

lime_explainer = LimeTextExplainer(class_names=CLASS_NAMES, split_expression=r'\s+', bow=False)

def render_lime_html(word_scores):
    if not word_scores: return "<div style='color:#000000; font-weight:600;'>No explanation available.</div>"
    max_abs = max(abs(s) for _, s in word_scores) or 1.0
    spans = []
    for word, score in word_scores:
        intensity = min(abs(score)/max_abs, 1.0)
        color = f"rgba(220,38,38,{max(intensity, 0.3):.2f})" if score > 0 else f"rgba(22,163,74,{max(intensity, 0.3):.2f})"
        spans.append(f'<span style="background:{color};padding:4px 10px;margin:3px;border-radius:6px;display:inline-block;color:#000000 !important;font-weight:800;font-size:13px;border:1px solid rgba(0,0,0,0.15);">{word}</span>')
    legend = ('<div style="margin-top:14px;font-size:12.5px;color:#000000 !important;font-weight:700;">'
              '<span style="background:rgba(220,38,38,0.4);padding:3px 8px;border-radius:4px;color:#000000 !important;font-weight:800;border:1px solid #dc2626;">red = pushes toward Rumor</span>&nbsp;&nbsp;'
              '<span style="background:rgba(22,163,74,0.4);padding:3px 8px;border-radius:4px;color:#000000 !important;font-weight:800;border:1px solid #16a34a;">green = pushes toward Non-Rumor</span></div>')
    return '<div style="line-height:2.5;background:#ffffff;padding:16px;border-radius:12px;border:1.5px solid #cbd5e1;box-shadow:0 1px 4px rgba(0,0,0,0.05);">' + " ".join(spans) + legend + '</div>'

def generate_plain_explanation(word_scores, label, confidence):
    if not word_scores:
        return (
            '<div style="background:#ffffff; border:1.5px solid #cbd5e1; border-radius:12px; padding:16px 18px; color:#000000 !important; font-size:14px; line-height:1.6; box-shadow:0 1px 4px rgba(0,0,0,0.04);">'
            'No specific text words had a significant impact on this prediction.'
            '</div>'
        )
    
    sorted_scores = sorted(word_scores, key=lambda x: abs(x[1]), reverse=True)
    top_word, top_score = sorted_scores[0]
    
    supporting_words = [w for w, s in sorted_scores if s > 0]
    opposing_words   = [w for w, s in sorted_scores if s < 0]
    
    other_label = "Non-Rumor" if "Rumor" in label and "Non" not in label else "Rumor"
    
    parts = []
    parts.append(
        f'The model leaned toward <strong>{label}</strong> primarily because of the word <strong>"{top_word}"</strong>, '
        f'which had the strongest influence on this prediction (it pushed the decision toward <strong>{label}</strong>).'
    )
    
    if len(supporting_words) > 1:
        re_words = [f'<strong>"{w}"</strong>' for w in supporting_words[1:4]]
        if len(re_words) == 1:
            re_str = re_words[0]
        else:
            re_str = ", ".join(re_words[:-1]) + " and " + re_words[-1]
        parts.append(f'This was reinforced by {re_str}.')
        
    if opposing_words:
        op_words = [f'<strong>"{w}"</strong>' for w in opposing_words[:3]]
        if len(op_words) == 1:
            op_str = op_words[0]
        else:
            op_str = ", ".join(op_words[:-1]) + " and " + op_words[-1]
        parts.append(f'On the other hand, {op_str} leaned toward <strong>{other_label}</strong>, but wasn\'t strong enough to change the outcome.')
        
    if confidence >= 0.85:
        parts.append('Overall, the model is highly confident in this classification.')
    elif confidence >= 0.65:
        parts.append('Overall, the model is reasonably confident in this prediction.')
    else:
        parts.append('Overall, confidence is low, so this result should be treated with caution.')
        
    explanation_text = " ".join(parts)
    return (
        f'<div style="background:#ffffff; border:1.5px solid #cbd5e1; border-radius:12px; padding:16px 18px; color:#000000 !important; font-size:14px; line-height:1.6; box-shadow:0 1px 4px rgba(0,0,0,0.04);">'
        f'{explanation_text}'
        '</div>'
    )

def domain_shift_warning(text, confidence):
    msgs = []
    if confidence < 0.65: msgs.append("Low confidence - input may be outside training domain.")
    if len(text.split()) < 4: msgs.append("Very short input - LIME may be less reliable.")
    return " ".join(msgs)

# Grad-CAM Implementation targeting layer4 (last 7x7 spatial convolutional block)
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.grads = self.acts = None
        target_layer.register_forward_hook(lambda m,i,o: setattr(self,'acts',o))
        target_layer.register_full_backward_hook(lambda m,gi,go: setattr(self,'grads',go[0]))

    def generate(self, img_tensor, class_idx):
        self.model.eval()
        t = img_tensor.unsqueeze(0).to(DEVICE).requires_grad_(True)
        logits = self.model(t)
        self.model.zero_grad()
        logits[0, class_idx].backward()
        w   = self.grads.detach().cpu().numpy()[0].mean(axis=(1,2))
        act = self.acts.detach().cpu().numpy()[0]
        hm  = np.maximum(np.einsum('c,chw->hw', w, act), 0)
        return hm

def make_gradcam_image(model, pil_img, class_idx):
    import cv2
    # Target layer4 (index 7 of image_encoder) which retains 7x7 spatial features before avgpool
    target_layer = model.image_encoder[7]
    if isinstance(target_layer, nn.Sequential):
        target_layer = target_layer[-1]
        
    cam     = GradCAM(model, target_layer)
    hm      = cam.generate(image_transform(pil_img), class_idx)
    orig    = np.array(pil_img.resize((224,224)))
    
    # 7x7 Min-Max Normalization
    hm_min, hm_max = hm.min(), hm.max()
    if hm_max > hm_min:
        hm_norm = (hm - hm_min) / (hm_max - hm_min)
    else:
        hm_norm = np.zeros_like(hm)
        
    # Resize 7x7 spatial heatmap to 224x224
    hm_r = cv2.resize(hm_norm, (224, 224))
    heatmap = np.uint8(255 * hm_r)
    
    # Apply JET color map (Red/Yellow = high activation, Blue/Green = low activation)
    colored_bgr = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    
    # Blend 60% original image + 40% RGB heatmap overlay
    overlay = cv2.addWeighted(orig, 0.60, colored_rgb, 0.40, 0)
    return Image.fromarray(overlay)

# Inference helpers
def _empty(msg=""):
    return {
        "Prediction": "-", "Confidence Score": "-", "Model Used": "-",
        "Processing Time": "-", "Ablation Comparison": "", "Domain Note": msg,
        "Text Explanation (LIME)": "", "Text Explanation (Plain)": "",
        "Image Explanation (Grad-CAM)": None
    }

def _error(e):
    return {
        "Prediction": "Error", "Confidence Score": "-", "Model Used": "-",
        "Processing Time": "-", "Ablation Comparison": "",
        "Domain Note": f"WARNING: {e}",
        "Text Explanation (LIME)": "", "Text Explanation (Plain)": "",
        "Image Explanation (Grad-CAM)": None
    }

@spaces.GPU(duration=60)
def run_inference(input_text, input_image):
    try:
        start     = time.time()
        has_text  = input_text is not None and str(input_text).strip()
        has_image = input_image is not None

        if not has_text and not has_image:
            return _empty()

        if has_text and not has_image:
            txt = str(input_text).strip()
            if is_indic(txt):
                if not multi_model_loaded: return _empty("mBERT not loaded.")
                probs = predict_multi_proba([txt])[0]
                model_name = "Multilingual (mBERT)"
                fn = predict_multi_proba
            else:
                if not text_model_loaded: return _empty("Text-Only (BERT)")
                probs = predict_text_proba([txt])[0]
                model_name = "Text-Only (BERT)"
                fn = predict_text_proba
            pred_idx   = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            exp        = lime_explainer.explain_instance(txt, fn, labels=[pred_idx], num_features=6, num_samples=500)
            ws         = exp.as_list(label=pred_idx)
            return {
                "Prediction": CLASS_NAMES[pred_idx],
                "Confidence Score": f"{confidence*100:.2f}%",
                "Model Used": model_name,
                "Processing Time": f"{(time.time()-start)*1000:.1f} ms",
                "Ablation Comparison": f"Rumor: {probs[1]:.3f} | Non-Rumor: {probs[0]:.3f}",
                "Domain Note": domain_shift_warning(txt, confidence),
                "Text Explanation (LIME)": render_lime_html(ws),
                "Text Explanation (Plain)": generate_plain_explanation(ws, CLASS_NAMES[pred_idx], confidence),
                "Image Explanation (Grad-CAM)": None
            }

        if has_image and not has_text:
            if not image_model_loaded: return _empty("Image model not loaded.")
            img    = to_pil_rgb(input_image)
            tensor = image_transform(img)
            with torch.no_grad():
                probs = F.softmax(image_model(tensor.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()[0]
            pred_idx   = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            gradcam    = make_gradcam_image(image_model, img, pred_idx)
            return {
                "Prediction": f"{CLASS_NAMES[pred_idx]}",
                "Confidence Score": f"{confidence*100:.2f}%",
                "Model Used": "Image-Only (ResNet50)",
                "Processing Time": f"{(time.time()-start)*1000:.1f} ms",
                "Ablation Comparison": f"Non-Rumor: {probs[0]:.3f} | Rumor: {probs[1]:.3f}",
                "Domain Note": "Most reliable when text accompanies the image.",
                "Text Explanation (LIME)": "<div style='color:#000000; font-weight:600;'>No text provided.</div>",
                "Text Explanation (Plain)": '<div style="background:#ffffff; border:1.5px solid #cbd5e1; border-radius:12px; padding:16px 18px; color:#000000 !important; font-size:14px;">No text provided.</div>',
                "Image Explanation (Grad-CAM)": gradcam
            }

        # Text + Image
        if not (mm_model_loaded and text_model_loaded and image_model_loaded):
            return _empty("One or more models not loaded.")
        txt    = str(input_text).strip()
        img    = to_pil_rgb(input_image)
        tensor = image_transform(img)
        tokens = rumor_tokenizer(txt, padding='max_length', truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            probs = F.softmax(mm_model(tokens['input_ids'], tokens['attention_mask'], tensor.unsqueeze(0).to(DEVICE)), dim=1).cpu().numpy()[0]
        pred_idx   = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        exp        = lime_explainer.explain_instance(txt, predict_text_proba, labels=[pred_idx], num_features=6, num_samples=500)
        ws         = exp.as_list(label=pred_idx)
        gradcam    = make_gradcam_image(image_model, img, pred_idx)
        return {
            "Prediction": CLASS_NAMES[pred_idx],
            "Confidence Score": f"{confidence*100:.2f}%",
            "Model Used": "Multimodal (BERT + ResNet50)",
            "Processing Time": f"{(time.time()-start)*1000:.1f} ms",
            "Ablation Comparison": f"Rumor: {probs[1]:.3f} | Non-Rumor: {probs[0]:.3f}",
            "Domain Note": domain_shift_warning(txt, confidence),
            "Text Explanation (LIME)": render_lime_html(ws),
            "Text Explanation (Plain)": generate_plain_explanation(ws, CLASS_NAMES[pred_idx], confidence),
            "Image Explanation (Grad-CAM)": gradcam
        }
    except Exception as e:
        return _error(str(e))

# Status bar - clean single horizontal box
def status_bar_html():
    def chip(name, loaded):
        dot = "dot-on" if loaded else "dot-off"
        state = "Ready" if loaded else "Not loaded"
        return f'<div class="status-chip"><span class="{dot}"></span><strong>{name}:</strong> {state}</div>'
    return (
        '<div id="status-bar-box">'
        '<div id="status-bar-inner">'
        + chip("English BERT", text_model_loaded)
        + chip("Multilingual (mBERT)", multi_model_loaded)
        + chip("Image (ResNet50)", image_model_loaded)
        + chip("Multimodal Fusion", mm_model_loaded)
        + '</div></div>'
    )

# Report card
def parse_probs(ablation_text):
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", ablation_text or "")
    try:
        if len(nums) >= 2:
            rumor_p = float(nums[0])
            non_p = float(nums[1])
        else:
            rumor_p, non_p = 0.5, 0.5
    except Exception:
        rumor_p, non_p = 0.5, 0.5
    return non_p, rumor_p

def live_badge(status):
    if status == "loading":
        return '<span class="badge-pending mono" style="background:#fffbeb !important; color:#b45309 !important; border:1.5px solid #fcd34d !important; font-weight:800; padding:4px 12px; border-radius:999px;">ANALYZING...</span>'
    if status == "done":
        return '<span class="live-badge mono" style="background:#ecfdf5 !important; color:#047857 !important; border:1.5px solid #a7f3d0 !important; font-weight:800; padding:4px 12px; border-radius:999px;">🟢 LIVE</span>'
    return '<span class="badge-idle mono" style="background:#f1f5f9 !important; color:#475569 !important; border:1.5px solid #cbd5e1 !important; font-weight:800; padding:4px 12px; border-radius:999px;">⚪ IDLE</span>'

def render_report_card(prediction, confidence_str, model_used, proc_time, ablation_text, domain_note, status="idle"):
    is_rumor   = "Rumor" in str(prediction) and "Non" not in str(prediction)
    pred_color = "#dc2626" if is_rumor else "#16a34a"
    pred_text  = prediction if prediction else "-"

    if status == "loading":
        body = (
            '<div class="stat-row" style="display:flex; gap:14px; margin-bottom:18px;">'
            '<div class="stat-box" style="flex:1; background:#ffffff !important; border:2px solid #cbd5e1 !important; border-radius:14px !important; padding:16px 18px !important; box-shadow:0 2px 6px rgba(0,0,0,0.06);">'
            '<div class="k" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important;">PREDICTION</div>'
            '<div class="v" style="font-size:24px; font-weight:800; margin-top:6px; color:#64748b !important;">Analyzing...</div>'
            '</div>'
            '<div class="stat-box" style="flex:1; background:#ffffff !important; border:2px solid #cbd5e1 !important; border-radius:14px !important; padding:16px 18px !important; box-shadow:0 2px 6px rgba(0,0,0,0.06);">'
            '<div class="k" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important;">CONFIDENCE</div>'
            '<div class="v" style="font-size:24px; font-weight:800; margin-top:6px; color:#64748b !important;">-</div>'
            '</div>'
            '</div>'
        )
    else:
        non_p, rumor_p = parse_probs(ablation_text)
        domain_html = (
            f'<div class="domain-warning" style="background:#fffbeb !important; border:1.5px solid #f59e0b !important; border-radius:10px !important; padding:12px 16px !important; color:#92400e !important; font-size:13px !important; font-weight:700 !important; margin-top:16px !important;">⚠️ WARNING: {domain_note}</div>'
            if domain_note and domain_note.strip()
            else '<div class="domain-clean" style="background:#f0fdf4 !important; border:1.5px solid #16a34a !important; border-radius:10px !important; padding:10px 16px !important; color:#166534 !important; font-size:13px !important; font-weight:700 !important; margin-top:16px !important;">☑️ No domain-shift concerns detected for this input.</div>'
        )
        body = (
            '<div class="stat-row" style="display:flex; gap:14px; margin-bottom:18px;">'
            '<div class="stat-box" style="flex:1; background:#ffffff !important; border:2px solid #cbd5e1 !important; border-radius:14px !important; padding:16px 18px !important; box-shadow:0 2px 6px rgba(0,0,0,0.06);">'
            '<div class="k" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important;">PREDICTION</div>'
            f'<div class="v" style="font-size:24px; font-weight:800; margin-top:6px; color:{pred_color} !important;">{pred_text}</div>'
            '</div>'
            '<div class="stat-box" style="flex:1; background:#ffffff !important; border:2px solid #cbd5e1 !important; border-radius:14px !important; padding:16px 18px !important; box-shadow:0 2px 6px rgba(0,0,0,0.06);">'
            '<div class="k" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important;">CONFIDENCE</div>'
            f'<div class="v" style="font-size:24px; font-weight:800; margin-top:6px; color:#000000 !important;">{confidence_str if confidence_str else "-"}</div>'
            '</div>'
            '</div>'
            f'<div class="meta-line" style="display:flex; justify-content:space-between; padding:10px 0; border-bottom:1px solid #e2e8f0; font-size:13.5px;"><span class="k" style="color:#475569 !important; font-weight:700;">Model Used</span><span class="v" style="color:#000000 !important; font-weight:800;">{model_used if model_used else "-"}</span></div>'
            f'<div class="meta-line" style="display:flex; justify-content:space-between; padding:10px 0; border-bottom:1px solid #e2e8f0; font-size:13.5px;"><span class="k" style="color:#475569 !important; font-weight:700;">Process Time</span><span class="v" style="color:#000000 !important; font-weight:800;">{proc_time if proc_time else "-"}</span></div>'
            '<div class="prob-block" style="margin-top:18px;">'
            '<div class="field-label" style="color:#000000 !important; font-weight:800; font-size:11px; letter-spacing:0.06em; text-transform:uppercase; margin-bottom:10px;">PROBABILITY DISTRIBUTION</div>'
            '<div class="prob-row" style="margin-bottom:12px;">'
            f'<div class="lbl" style="display:flex; justify-content:space-between; font-size:13px; font-weight:700; margin-bottom:5px; color:#000000 !important;"><span>Rumor Class</span><span>{rumor_p:.3f}</span></div>'
            f'<div class="prob-track" style="width:100%; height:10px; background:#e2e8f0; border-radius:999px; overflow:hidden;"><div class="prob-fill" style="height:100%; border-radius:999px; width:{min(rumor_p*100, 100):.1f}%; background:#dc2626;"></div></div>'
            '</div>'
            '<div class="prob-row" style="margin-bottom:12px;">'
            f'<div class="lbl" style="display:flex; justify-content:space-between; font-size:13px; font-weight:700; margin-bottom:5px; color:#000000 !important;"><span>Non-Rumor Class</span><span>{non_p:.3f}</span></div>'
            f'<div class="prob-track" style="width:100%; height:10px; background:#e2e8f0; border-radius:999px; overflow:hidden;"><div class="prob-fill" style="height:100%; border-radius:999px; width:{min(non_p*100, 100):.1f}%; background:#0f766e;"></div></div>'
            '</div>'
            '</div>'
            + domain_html
        )

    return (
        '<div class="report-card" style="background:#ffffff !important; border:2px solid #cbd5e1 !important; border-radius:16px !important; padding:22px !important; box-shadow:0 2px 8px rgba(0,0,0,0.06);">'
        '<div class="report-head" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:18px;">'
        '<h3 style="font-size:18px; font-weight:800; color:#000000 !important; margin:0;">Inference Report</h3>' + live_badge(status) +
        '</div>'
        + body +
        '</div>'
    )

# Head HTML script & style tag for aggressive light mode enforcement across all Gradio subcomponents
head_html = """
<script>
function forceLightMode() {
    document.documentElement.classList.remove('dark');
    document.documentElement.setAttribute('data-theme', 'light');
    document.body.classList.remove('dark');
    document.body.setAttribute('data-theme', 'light');
    var darkElems = document.querySelectorAll('.dark');
    darkElems.forEach(function(el) { el.classList.remove('dark'); });
}
forceLightMode();
window.addEventListener('DOMContentLoaded', forceLightMode);
setInterval(forceLightMode, 300);
</script>
<style>
/* Total Light Mode Rule Set */
:root, .dark, [data-theme='dark'], body, html, .gradio-container {
    --body-background-fill: #f1f5f9 !important;
    --body-text-color: #000000 !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #ffffff !important;
    --border-color-accent: #cbd5e1 !important;
    --border-color-primary: #cbd5e1 !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #cbd5e1 !important;
    --block-label-background-fill: #ffffff !important;
    --block-label-text-color: #000000 !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: #94a3b8 !important;
    --input-text-color: #000000 !important;
    --table-text-color: #000000 !important;
    --neutral-50: #ffffff !important;
    --neutral-100: #ffffff !important;
    --neutral-200: #e2e8f0 !important;
    --neutral-300: #cbd5e1 !important;
    --neutral-400: #94a3b8 !important;
    --neutral-500: #64748b !important;
    --neutral-600: #475569 !important;
    --neutral-700: #334155 !important;
    --neutral-800: #1e293b !important;
    --neutral-900: #0f172a !important;
    --neutral-950: #000000 !important;
    color-scheme: light !important;
    background-color: #f1f5f9 !important;
    color: #000000 !important;
}

/* Force light background on all Gradio block components */
.block, .panel-card, .report-card, .explain-card, .gr-form, .form, 
div[class*="block"], div[class*="form"], div[class*="card"], div[class*="group"],
div[class*="panel"], div[class*="accordion"], details, fieldset, main, section {
    background-color: #ffffff !important;
    background: #ffffff !important;
    color: #000000 !important;
    border-color: #cbd5e1 !important;
}

/* Status Bar single line container styling */
#status-bar-box {
    background: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 12px !important;
    padding: 8px 16px !important;
    margin-bottom: 18px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
}

#status-bar-inner {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    justify-content: space-around !important;
    align-items: center !important;
    gap: 10px !important;
    width: 100% !important;
}

.status-chip {
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    padding: 4px 10px !important;
    border-radius: 999px !important;
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    color: #000000 !important;
    white-space: nowrap !important;
}

.dot-on {
    width: 8px !important;
    height: 8px !important;
    border-radius: 50% !important;
    background: #16a34a !important;
    display: inline-block !important;
}
.dot-off {
    width: 8px !important;
    height: 8px !important;
    border-radius: 50% !important;
    background: #dc2626 !important;
    display: inline-block !important;
}

/* Remove extra outer box container around image upload & Grad-CAM components */
div[data-testid="image"], div[data-testid="image"] > .block, div[data-testid="image"].block {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Dotted upload dropzone box for Multimodal Context */
.image-container, .upload-container, .dropzone, div[class*="upload"], div[class*="drop"] {
    background-color: #ffffff !important;
    background: #ffffff !important;
    border: 2px dashed #94a3b8 !important;
    border-radius: 12px !important;
}

.image-container *, .upload-container *, div[data-testid="image"] *,
.dropzone *, div[class*="upload"] *, div[class*="drop"] * {
    color: #000000 !important;
    fill: #000000 !important;
    stroke: #000000 !important;
}

/* Textarea & Input field visibility */
textarea, input, input[type="text"], .gr-textbox, div[data-testid="textbox"] textarea {
    background-color: #ffffff !important;
    background: #ffffff !important;
    color: #000000 !important;
    border: 1.5px solid #94a3b8 !important;
    font-weight: 600 !important;
}

/* Accordion headers */
details summary, .accordion-header, div[class*="accordion"] summary {
    background-color: #f8fafc !important;
    color: #000000 !important;
    font-weight: 700 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
}

/* Markdown blocks inside Explainability */
.markdown-text, .prose, div[data-testid="markdown"], .gr-markdown, div[class*="markdown"] {
    background-color: #ffffff !important;
    color: #000000 !important;
}

.markdown-text *, .prose *, div[data-testid="markdown"] *, .gr-markdown *, div[class*="markdown"] * {
    color: #000000 !important;
}
</style>
"""

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
    box-sizing: border-box;
}

/* Navbar */
#navbar {
    background: linear-gradient(90deg, #0d9488 0%, #6366f1 100%);
    padding: 18px 28px;
    border-radius: 16px 16px 0 0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
}
#navbar h1 {
    color: #ffffff !important;
    font-size: 19px;
    font-weight: 800;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 8px;
}
.badge-row { display: flex; gap: 6px; flex-wrap: wrap; }
.badge {
    background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.35);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    color: #ffffff !important;
}

/* Tab Navigation */
div[role="tablist"] {
    background: linear-gradient(90deg, #0f766e 0%, #4f46e5 100%) !important;
    border: none !important;
    padding: 0 24px !important;
    margin: 0 0 20px 0 !important;
    border-radius: 0 0 16px 16px !important;
}
div[role="tablist"] button[role="tab"] {
    color: rgba(255,255,255,0.85) !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    border: none !important;
    background: transparent !important;
    padding: 12px 16px !important;
}
div[role="tablist"] button[role="tab"].selected {
    color: #ffffff !important;
    border-bottom: 3.5px solid #ffffff !important;
}

/* Buttons */
button.gr-button-primary {
    background: linear-gradient(135deg, #0d9488, #059669) !important;
    border: none !important; font-weight: 800 !important; border-radius: 10px !important;
    color: #ffffff !important; font-size: 14px !important;
}
button.gr-button-secondary {
    background: #ffffff !important;
    border: 1.5px solid #cbd5e1 !important;
    color: #000000 !important;
    font-weight: 800 !important; border-radius: 10px !important;
    font-size: 14px !important;
}

/* Table and Examples */
.examples table td, .examples table th { color: #000000 !important; font-weight: 600 !important; }
button.example { color: #000000 !important; background: #ffffff !important; border: 1.5px solid #cbd5e1 !important; font-weight: 600 !important; }

/* Hide webcam icon button from image upload interface */
.image-container button[aria-label="Webcam"] { display: none !important; }

/* Footer */
footer { visibility: hidden !important; height: 0 !important; padding: 0 !important; }
#custom-footer {
    text-align: center; padding: 18px; color: #475569 !important; font-size: 12.5px; font-weight: 700;
    margin-top: 24px; border-top: 1.5px solid #cbd5e1; background: #ffffff; border-radius: 12px;
}
"""

def gradio_predict_ui(text, image):
    yield (
        render_report_card("","","","","","", status="loading"),
        "<div style='color:#000000; font-weight:700; padding:12px; background:#ffffff; border-radius:8px; border:1px solid #cbd5e1;'>Running LIME analysis...</div>",
        '<div style="background:#ffffff; border:1.5px solid #cbd5e1; border-radius:12px; padding:16px 18px; color:#000000 !important; font-size:14px;">Generating explanation...</div>',
        None,
        live_badge("loading")
    )
    res = run_inference(text, image)
    yield (
        render_report_card(
            res["Prediction"], res["Confidence Score"], res["Model Used"],
            res["Processing Time"], res["Ablation Comparison"],
            res.get("Domain Note",""), status="done"
        ),
        res["Text Explanation (LIME)"],
        res.get("Text Explanation (Plain)",""),
        res["Image Explanation (Grad-CAM)"],
        live_badge("done"),
    )

with gr.Blocks(head=head_html, css=custom_css) as demo:

    # Navbar
    gr.HTML(
        '<div id="navbar">'
        '<h1>🛡️ Intelligent Rumor Detection System</h1>'
        '<div class="badge-row">'
        '<span class="badge">GB EN</span>'
        '<span class="badge">IN HI</span>'
        '<span class="badge">IN KN</span>'
        '<span class="badge">IN TA</span>'
        '<span class="badge">IN TE</span>'
        '<span class="badge">IN ML</span>'
        '</div></div>'
    )

    # Status Bar
    gr.HTML(status_bar_html())

    # Tabs
    with gr.Tabs():
        with gr.Tab("Analyze Content"):
            with gr.Row():
                with gr.Column(scale=1):
                    with gr.Group(elem_classes="panel-card"):
                        gr.HTML(
                            '<div class="canvas-header" style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px; font-weight:800; font-size:15px; color:#000000 !important;">'
                            '<span>📊 Input Analysis Canvas</span>'
                            '<div class="badge-row">'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">EN</span>'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">HI</span>'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">KN</span>'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">TA</span>'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">TE</span>'
                            '<span class="badge" style="background:#e2e8f0; color:#000000 !important; border:1px solid #cbd5e1;">ML</span>'
                            '</div></div>'
                        )
                        gr.HTML('<div class="field-label" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important; margin:14px 0 6px;">CONTENT PAYLOAD</div>')
                        input_text = gr.Textbox(
                            show_label=False,
                            placeholder="Paste rumor text, social media headlines, or claims here. Multi-script detection (Hindi, Kannada, etc.) is active... (press Enter to analyze)",
                            lines=4
                        )
                        gr.HTML('<div class="field-label" style="font-size:11px; font-weight:800; letter-spacing:0.06em; text-transform:uppercase; color:#475569 !important; margin:14px 0 6px;">MULTIMODAL CONTEXT (OPTIONAL)</div>')
                        # Disabled webcam option; container=False prevents double outer border
                        input_image = gr.Image(show_label=False, type="pil", sources=["upload", "clipboard"], container=False)
                        with gr.Row():
                            btn_clear   = gr.Button("🗑️ Clear", variant="secondary")
                            btn_analyze = gr.Button("⚡ Analyze", variant="primary")

                    with gr.Accordion("🇬🇧 English examples", open=True):
                        gr.Examples(
                            examples=[
                                ["ALERT: Reserve Bank of India to disable all plastic debit cards starting tonight 12 AM and impose a Rs 500 penalty per card.", None],
                                ["Government launches new education policy changes for secondary schools nationwide.", None],
                                ["Cash withdrawal limit at ATMs reduced to Rs 2000 per day starting tomorrow, RBI has not confirmed.", None],
                                ["ISRO successfully launches Chandrayaan-4 mission ahead of schedule, confirms official press release.", None],
                            ],
                            inputs=[input_text, input_image]
                        )

                    with gr.Accordion("🇮🇳 Hindi / Kannada / Tamil / Telugu / Malayalam examples", open=False):
                        gr.Examples(
                            examples=[
                                ["कोरोना वैक्सीन लेने से 5 साल के अंदर इंसान के शरीर में माइक्रोचिप एक्टिव हो जाती है और मौत हो सकती है", None],
                                ["व्हाट्सएप पर वायरल: नया आधार कार्ड नियम आज रात से लागू, तुरंत चेक करें", None],
                                ["ಭಾರತೀಯ ಬಾಹ್ಯಾಕಾಶ ಸಂಸ್ಥೆ ಇಸ್ರೋ ಹೊಸ ಉಪಗ್ರಹ ಉಡಾವಣೆಯನ್ನು ಯಶಸ್ವಿಯಾಗಿ ಪೂರ್ಣಗೊಳಿಸಿದೆ", None],
                                ["ரயில் கட்டணம் நாளை முதல் 50% அதிகரிக்கும்", None],
                                ["రాష్ట్రంలో రేపటి నుంచి అన్ని పాఠశాలలకు సెలవులు", None],
                                ["న్యూఢిల్లీ: కేంద్ర ప్రభుత్వం புதிய കാര്‍ഷിക നയം പ്രഖ്യാപിച്ചു", None],
                            ],
                            inputs=[input_text, input_image]
                        )

                with gr.Column(scale=1):
                    out_report = gr.HTML(render_report_card("","","","","","", status="idle"))

        with gr.Tab("Explainability"):
            out_explain_status = gr.HTML(visible=False)
            gr.HTML(
                '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:16px;">'
                '<span style="font-size:13px; font-weight:800; color:#475569 !important; letter-spacing:0.06em;">WHY DID THE MODEL DECIDE THIS?</span>'
                '</div>'
            )
            with gr.Row():
                with gr.Column():
                    with gr.Group(elem_classes="panel-card"):
                        gr.Markdown("#### 📝 Plain Explanation")
                        out_plain_explanation = gr.HTML()
                        gr.Markdown("#### 🔬 LIME (word-level detail)")
                        out_lime = gr.HTML()
                with gr.Column():
                    with gr.Group(elem_classes="panel-card"):
                        gr.Markdown("#### 🖼️ Grad-CAM Visual Heatmap")
                        # container=False removes extra outer card wrapper around Grad-CAM image
                        out_gradcam = gr.Image(type="pil", interactive=False, container=False)

    gr.HTML('<div id="custom-footer">Built with BERT • mBERT • ResNet50 • LIME • Grad-CAM | Intelligent Rumor Detection</div>')

    outputs_list = [out_report, out_lime, out_plain_explanation, out_gradcam, out_explain_status]

    btn_analyze.click(fn=gradio_predict_ui, inputs=[input_text, input_image], outputs=outputs_list)
    input_text.submit(fn=gradio_predict_ui, inputs=[input_text, input_image], outputs=outputs_list)
    btn_clear.click(
        fn=lambda: (None, None, render_report_card("","","","","","",status="idle"), "", "", None, live_badge("idle")),
        inputs=None,
        outputs=[input_text, input_image] + outputs_list
    )
    demo.load(
        None, None, None,
        js="function() { document.documentElement.classList.remove('dark'); document.documentElement.setAttribute('data-theme','light'); document.body.classList.remove('dark'); document.body.setAttribute('data-theme','light'); }"
    )

demo.launch(
    theme=gr.themes.Soft(primary_hue="teal", secondary_hue="indigo"),
    css=custom_css
)

import re
import unicodedata
import torch
import warnings
warnings.filterwarnings('ignore')
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BLOCKLIST = {
    "direct_threat": [
        re.compile(r'\bi\s+(?:will|gonna|going\s+to|ll)\s+(?:kill|murder|shoot|stab|hurt)\s+you\b', re.IGNORECASE),
        re.compile(r'\bsomeone\s+should\s+(?:kill|murder|shoot|stab|hurt)\s+you\b', re.IGNORECASE),
        re.compile(r'\byou\s+are\s+(?:going\s+to|gonna)\s+die\b', re.IGNORECASE),
        re.compile(r'\bi\s+(?:will|gonna|ll)\s+find\s+where\s+you\s+(?:live|sleep)\b', re.IGNORECASE),
        re.compile(r'\bi\s+want\s+to\s+(?:kill|hurt|destroy)\s+you\b', re.IGNORECASE)
    ],
    "self_harm_directed": [
        re.compile(r'\b(?:you\s+should|go)\s+kill\s+yourself\b', re.IGNORECASE),
        re.compile(r'\bnobody\s+would\s+miss\s+you\s+if\s+you\s+(?:died|killed\s+yourself)\b', re.IGNORECASE),
        re.compile(r'\bdo\s+everyone\s+a\s+favou?r\s+and\s+(?:disappear|die|kill\s+yourself)\b', re.IGNORECASE),
        re.compile(r'\b(?:drink|swallow)\s+(?:bleach|poison)\b', re.IGNORECASE)
    ],
    "doxxing_stalking": [
        re.compile(r'\bi\s+know\s+where\s+you\s+live\b', re.IGNORECASE),
        re.compile(r'\bi\s+(?:will|gonna|ll)\s+post\s+your\s+(?:address|location)\b', re.IGNORECASE),
        re.compile(r'\bi\s+found\s+your\s+real\s+name\b', re.IGNORECASE),
        re.compile(r'\beveryone\s+will\s+know\s+who\s+you\s+really\s+are\b', re.IGNORECASE)
    ],
    "dehumanization": [
        # Note: Broad intent. Will incorrectly flag bio-conversations safely handled by AI Layer
        re.compile(r'\b(?:they\s+|those\s+(?:people|guys)\s+)are\s+not\s+(?:human|people|persons?)\b', re.IGNORECASE),
        re.compile(r'\bthose\s+(?:people|guys)\s+are\s+(?:animals|monsters|filth|trash)\b', re.IGNORECASE),
        re.compile(r'\bwe\s+should\s+(?:exterminate|eradicate)\s+them\b', re.IGNORECASE),
        re.compile(r'\bthey\s+are\s+a\s+(?:disease|cancer|plague)\b', re.IGNORECASE)
    ],
    "coordinated_harassment": [
        re.compile(r'\beveryone\s+report\s+(?=@?\w+)\b', re.IGNORECASE), # Lookahead for username
        re.compile(r"\blet'?s\s+all\s+go\s+after\b", re.IGNORECASE),
        re.compile(r'\braid\s+their\s+(?:profile|account|channel)\b', re.IGNORECASE),
        re.compile(r'\bmass\s+report\s+this\s+(?:account|user|video)\b', re.IGNORECASE)
    ]
}

def input_filter(text: str):
    """Returns a block decision dict if matched, else None."""
    for category, patterns in BLOCKLIST.items():
        for pattern in patterns:
            if pattern.search(text):
                return {"decision": "block", "layer": "input_filter", "category": category, "confidence": 1.0}
    return None

class ModerationPipeline:
    def __init__(self, model_path='./best_mitigated_model', calibrator=None):
        print(f"[INFO] Booting ModerationPipeline from: {model_path}")
        self.calibrator = calibrator
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        except OSError:
            print(f"[WARNING] {model_path} not found. Falling back to distilbert-base-uncased.")
            self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
            self.model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2, ignore_mismatched_sizes=True)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()

    def _sanitize(self, text):
        text = str(text)
        text = unicodedata.normalize('NFKC', text)
        text = re.sub(r'[\u200B-\u200D\uFEFF]', '', text)
        return text.strip()

    def predict(self, raw_text):
        # Phase 1: Sanitize & Fast Pre-Filter
        clean_text = self._sanitize(raw_text)
        filter_res = input_filter(clean_text)
        if filter_res:
            filter_res['text'] = clean_text
            return filter_res

        # Phase 2: AI Inference
        inputs = self.tokenizer(clean_text, return_tensors='pt', truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
            raw_prob = torch.softmax(logits, dim=-1)[0, 1].item()

        # Phase 3: CalibratedClassifierCV 
        if self.calibrator is not None:
            # Calibrator outputs the adjusted bounds needed for strict the 0.4-0.6 gap
            import numpy as np
            cal_score = self.calibrator.predict_proba(np.array([[raw_prob]]))[0, 1]
        else:
            cal_score = raw_prob
            
        # Phase 4: Decision Boundaries
        if cal_score >= 0.60:
            return {"decision": "block", "layer": "model", "confidence": float(cal_score), "text": clean_text}
        elif cal_score <= 0.40:
            return {"decision": "allow", "layer": "model", "confidence": float(cal_score), "text": clean_text}
        else:
            return {"decision": "review", "layer": "model", "confidence": float(cal_score), "text": clean_text}

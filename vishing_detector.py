

import os
import re
import json
import wave
import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple

logger = logging.getLogger(__name__)


TRIGGER_CATEGORIES = {

    "banking_fraud": {
        "weight": 3.0,
        "triggers": [
            "безопасный счёт", "безопасный счет", "защитный счёт", "защитный счет",
            "резервный счёт", "резервный счет", "специальный счёт", "специальный счет",
            "страховой счёт", "страховой счет", "зеркальный счёт", "зеркальный счет",
            "ячейка безопасности", "сохранная ячейка",
            "перевести деньги", "перевести средства", "перевод средств",
            "перевести на счёт", "перевести на счет",
            "снять деньги", "снять наличные", "снять средства",
            "обналичить", "вывести деньги", "вывести средства",
            "заблокирована карта", "заблокирован счёт", "заблокирован счет",
            "блокировка карты", "блокировка счёта", "блокировка счета",
            "несанкционированный доступ", "несанкционированная операция",
            "несанкционированное списание", "подозрительная операция",
            "подозрительная транзакция", "подозрительный перевод",
            "мошенническая операция", "мошеннический перевод",
            "списание средств", "попытка списания",
            "кредит на ваше имя", "кредит на ваши данные", "оформлен кредит",
            "оформлена заявка на кредит", "заявка на кредит",
        ],
    },

    
    "urgency_pressure": {
        "weight": 2.5,
        "triggers": [
            "срочно", "немедленно", "прямо сейчас", "как можно скорее",
            "в течение часа", "в ближайшее время", "времени мало",
            "нельзя терять время", "не теряйте время", "каждая минута",
            "опасность", "угроза", "риск потери",
            "потеряете деньги", "потеряете средства", "потеряете все",
            "потеряете свои", "лишитесь средств", "лишитесь денег",
            "пока не поздно", "действовать быстро", "действуйте быстро",
            "иначе будет поздно", "пока ещё можно", "пока еще можно",
            "никому не говорите", "никому не рассказывайте",
            "не сообщайте никому", "строго конфиденциально",
            "не кладите трубку", "не вешайте трубку",
            "оставайтесь на линии", "не прерывайте разговор",
        ],
    },

    
    "impersonation": {
        "weight": 2.0,
        "triggers": [
            "служба безопасности", "отдел безопасности",
            "служба финансового мониторинга", "финансовый мониторинг",
            "центральный банк", "центробанк",
            "следственный комитет", "прокуратура",
            "полиция", "сотрудник полиции", "следователь",
            "капитан полиции", "майор полиции", "старший следователь",
            "сотрудник банка", "менеджер банка", "руководитель отдела",
            "начальник отдела", "старший специалист",
            "федеральная служба", "росфинмониторинг",
            "уголовное дело", "возбуждено дело",
            "идёт расследование", "идет расследование",
            "ведётся проверка", "ведется проверка",
        ],
    },

    
    "personal_data_request": {
        "weight": 3.0,
        "triggers": [
            "номер карты", "данные карты", "реквизиты карты",
            "cvv", "cvc", "код на обратной стороне", "код карты",
            "пин код", "пин-код", "пинкод",
            "код из смс", "код из сообщения", "смс код", "смс-код",
            "одноразовый пароль", "одноразовый код",
            "подтвердите код", "назовите код", "продиктуйте код",
            "скажите код", "сообщите код",
            "паспортные данные", "серия и номер паспорта",
            "снилс", "инн",
            "логин и пароль", "данные для входа",
            "личный кабинет", "войти в приложение",
            "установить приложение", "скачать программу",
            "удалённый доступ", "удаленный доступ",
            "teamviewer", "anydesk", "ammyy",
        ],
    },

    
    "transfer_instructions": {
        "weight": 3.5,
        "triggers": [
            "перевести на карту", "перевод на карту",
            "на номер карты", "на счёт номер", "на счет номер",
            "через банкомат", "подойдите к банкомату", "найдите банкомат",
            "через терминал", "через кассу",
            "отправить перевод", "сделать перевод",
            "переведите сумму", "переведите деньги",
            "внести на счёт", "внести на счет",
            "положить на счёт", "положить на счет",
            "криптовалюта", "биткоин", "bitcoin",
            "электронный кошелёк", "электронный кошелек",
            "qiwi", "киви", "юмани",
        ],
    },

    
    "social_engineering": {
        "weight": 2.0,
        "triggers": [
            "ваш родственник", "ваш сын", "ваша дочь", "ваш внук",
            "попал в аварию", "попал в дтп", "сбил человека",
            "задержан полицией", "находится в полиции",
            "нужна помощь", "нужны деньги", "нужна сумма",
            "залог", "выкуп", "откуп",
            "чтобы не возбуждали дело", "чтобы отпустили",
            "компенсация", "вам положена выплата",
            "выигрыш", "вы выиграли", "приз",
            "возврат средств", "вернуть деньги",
            "переплата", "задолженность",
            "инвестиция", "выгодное предложение", "гарантированный доход",
        ],
    },

    
    "manipulation": {
        "weight": 1.5,
        "triggers": [
            "для вашей безопасности", "в целях безопасности",
            "для защиты ваших", "чтобы защитить ваши",
            "мы зафиксировали", "нами зафиксирована",
            "система зафиксировала", "обнаружена попытка",
            "вы подтверждали", "вы совершали",
            "вы оформляли", "вы подавали заявку",
            "это не вы", "если это не вы",
            "подтвердите вашу личность", "подтвердите данные",
            "верифицировать", "верификация",
            "вам ничего не угрожает", "не беспокойтесь",
            "мы вам поможем", "мы всё решим", "мы все решим",
            "доверьтесь нам", "следуйте инструкциям",
            "нужно действовать по инструкции",
        ],
    },
}


FRAUD_PATTERNS = [
    
    (r"(назов|скаж|продиктуй|сообщ|подтверд)\w*\s+(код|пароль|цифр)", 4.0),
    
    (r"перевес?т[иь]\s+\w*\s*(на|в)\s+(безопасн|защитн|резервн|специальн|страхов)", 5.0),
    
    (r"(потеря|лиш|спис)\w+\s+(денег|средств|денежн|сбережен)", 3.0),
    
    (r"(сотрудник|специалист|представитель)\s+(банк|полиц|безопасности|следствен)", 2.5),
    
    (r"(установ|скач|загруз)\w+\s+(приложени|програм|teamviewer|anydesk)", 4.0),
    
    (r"(номер|данные|реквизит)\w*\s+(карт|счёт|счет)", 3.0),
    
    (r"никому\s+не\s+(говор|рассказ|сообщ)", 4.0),
    
    (r"не\s+(клад|веш|бросай)\w*\s+трубку", 3.5),
    
    (r"(оформл|взя[тл]|подан)\w*\s+(кредит|заявк|займ)", 3.0),
    
    (r"(возбужден|заведен|открыт)\w*\s+(дел[оа]|расследован)", 2.5),
]


class VishingDetector:
    

    def __init__(self, vosk_model_path: Optional[str] = None, threshold: float = 8.0):
       
        self.threshold = threshold
        self.model = None
        self._init_vosk(vosk_model_path)

    def _init_vosk(self, model_path: Optional[str]):
        """Инициализация Vosk ASR"""
        try:
            from vosk import Model, SetLogLevel
            SetLogLevel(-1)  

            if model_path and os.path.isdir(model_path):
                self.model = Model(model_path)
                logger.info(f"Vosk model loaded from: {model_path}")
            else:
                
                try:
                    downloaded_model = Model(lang="ru")
                    self.model = downloaded_model
                    logger.info("Vosk Russian model auto-downloaded")
                except Exception as e:
                    logger.warning(
                        f"Vosk model not available: {e}. "
                        "Download from https://alphacephei.com/vosk/models "
                        "and pass path via --model argument."
                    )
        except ImportError:
            logger.warning(
                "Vosk not installed. Install: pip install vosk. "
                "ASR-based detection will be disabled."
            )

    def transcribe(self, wav_path: str) -> str:
        
        if self.model is None:
            return ""

        from vosk import KaldiRecognizer

        wf = wave.open(wav_path, "rb")
        sample_rate = wf.getframerate()

        rec = KaldiRecognizer(self.model, sample_rate)
        rec.SetWords(True)

        text_parts = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                if result.get("text"):
                    text_parts.append(result["text"])

        final = json.loads(rec.FinalResult())
        if final.get("text"):
            text_parts.append(final["text"])

        wf.close()
        return " ".join(text_parts).lower()

    def analyze_text(self, text: str) -> Dict:
        
        if not text:
            return {
                "total_score": 0.0,
                "category_scores": {},
                "matched_triggers": [],
                "matched_patterns": [],
                "trigger_density": 0.0,
                "categories_hit": 0,
            }

        text_lower = text.lower()
        total_score = 0.0
        category_scores = {}
        matched_triggers = []

        
        for cat_name, cat_info in TRIGGER_CATEGORIES.items():
            cat_score = 0.0
            cat_matches = []
            for trigger in cat_info["triggers"]:
                count = text_lower.count(trigger.lower())
                if count > 0:
                    
                    score = cat_info["weight"] * (1 + 0.3 * (count - 1))
                    cat_score += score
                    cat_matches.append((trigger, count))
            category_scores[cat_name] = cat_score
            total_score += cat_score
            matched_triggers.extend(cat_matches)

        
        matched_patterns = []
        for pattern, weight in FRAUD_PATTERNS:
            matches = re.findall(pattern, text_lower)
            if matches:
                total_score += weight * len(matches)
                matched_patterns.append((pattern, len(matches), weight))

        
        word_count = max(len(text.split()), 1)
        trigger_density = len(matched_triggers) / word_count

        
        if trigger_density > 0.05:
            total_score *= 1.2
        if trigger_density > 0.10:
            total_score *= 1.3

        
        categories_hit = sum(1 for s in category_scores.values() if s > 0)
        if categories_hit >= 3:
            total_score *= 1.15
        if categories_hit >= 5:
            total_score *= 1.25

        return {
            "total_score": total_score,
            "category_scores": category_scores,
            "matched_triggers": matched_triggers,
            "matched_patterns": matched_patterns,
            "trigger_density": trigger_density,
            "categories_hit": categories_hit,
        }

    def extract_audio_features(self, wav_path: str) -> Dict:
        
        try:
            import librosa
            y, sr = librosa.load(wav_path, sr=16000, duration=120)

            rms = librosa.feature.rms(y=y)[0]
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

            
            frame_energy = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
            threshold = np.mean(frame_energy) * 0.3
            voice_ratio = np.sum(frame_energy > threshold) / len(frame_energy)

            return {
                "rms_mean": float(np.mean(rms)),
                "zcr_mean": float(np.mean(zcr)),
                "mfcc0_mean": float(np.mean(mfccs[0])),
                "voice_ratio": float(voice_ratio),
            }
        except ImportError:
            logger.warning("librosa not installed. Audio features disabled.")
            return {}
        except Exception as e:
            logger.warning(f"Audio feature extraction failed: {e}")
            return {}

    def predict(self, wav_path: str) -> Tuple[int, float, Dict]:
        
        text = self.transcribe(wav_path)

        
        text_analysis = self.analyze_text(text)

        
        audio_features = self.extract_audio_features(wav_path)

        python3 -m venv .venv
        final_score = text_analysis["total_score"]

        
        label = 0 if final_score >= self.threshold else 1

        details = {
            "transcript": text,
            "text_analysis": text_analysis,
            "audio_features": audio_features,
            "final_score": final_score,
            "threshold": self.threshold,
        }

        return label, final_score, details

    def predict_label(self, wav_path: str) -> int:
        
        label, _, _ = self.predict(wav_path)
        return label

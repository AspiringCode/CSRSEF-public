import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, AutoProcessor, AutoModel
import torch.nn.functional as F

class VisionModel:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu"):
        self.device = device
        print(f"Loading Vision Model: {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        self.prompts = ["an indoor scene", "an outdoor scene"]
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            self.text_features = self.model.get_text_features(**inputs.to(self.device))
            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)

    def predict(self, image: np.ndarray) -> dict:
        """
        Returns:
            p_indoor: float 0-1
            embedding: np.ndarray (size 512 or similar)
            confidence: float (logit margin)
        """
        pil_image = Image.fromarray(image)
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.get_image_features(**inputs)
            img_feats = outputs / outputs.norm(dim=-1, keepdim=True)
            
            # Similarity
            similarity = (img_feats @ self.text_features.T).softmax(dim=-1)
            p_indoor = similarity[0][0].item() # 0 is "indoor"
            
            # Confidence roughly can be max_prob
            confidence = similarity.max().item()

        return {
            "p_indoor": p_indoor,
            "embedding": img_feats.cpu().numpy().flatten(),
            "confidence": confidence
        }

class AudioModel:
    def __init__(self, model_name="laion/clap-htsat-unfused", device="cpu"):
        self.device = device
        print(f"Loading Audio Model: {model_name}...")
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        
        self.prompts = ["indoor soundscape", "outdoor soundscape"]
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            self.text_features = self.model.get_text_features(**inputs.to(self.device))
            self.text_features /= self.text_features.norm(dim=-1, keepdim=True)

    def predict(self, audio_chunk: np.ndarray, sr: int) -> dict:
        """
        Returns:
            p_indoor: float 0-1
            embedding: np.ndarray
        """
        # CLAP expects specific SR usually 48k, processor handles resampling ideally or we must?
        # HuggingFace processor usually handles resampling if raw audio is passed
        # The audio chunk comes recorded at 48k, in order to actually hear it, it gets split into right and left channels, with the 
        # left channel being the one that is played. The audio is mono, that is why only the left audio comes in. The audio splitting is already handled by the 
        
        inputs = self.processor(audios=audio_chunk, sampling_rate=sr, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.get_audio_features(**inputs)
            audio_feats = outputs / outputs.norm(dim=-1, keepdim=True)
            
            similarity = (audio_feats @ self.text_features.T).softmax(dim=-1)
            p_indoor = similarity[0][0].item()
            
            confidence = similarity.max().item()

        return {
            "p_indoor_aud": p_indoor,
            "embedding": audio_feats.cpu().numpy().flatten(),
            "confidence": confidence
        }

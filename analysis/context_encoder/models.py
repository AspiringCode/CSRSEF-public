"""
File: models.py
Last edited: 2026-03-26
Description: Implements models functionality for the analysis package.
"""

import os

import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, AutoModel, ClapProcessor
import torch.nn.functional as F


def _offline_kwargs() -> dict:
    offline = os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    return {"local_files_only": True} if offline else {}


class VisionModel:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu"):
        self.device = device
        print(f"Loading Vision Model: {model_name}...")
        load_kwargs = _offline_kwargs()
        self.model = CLIPModel.from_pretrained(model_name, **load_kwargs).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name, **load_kwargs)
        
        self.prompts = ["an indoor scene", "an outdoor scene"]
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs.to(self.device))
            if hasattr(text_features, 'text_embeds'):
                text_features = text_features.text_embeds
            elif not isinstance(text_features, torch.Tensor):
                # Handle non-tensor outputs
                if hasattr(text_features, 'pooler_output'):
                    text_features = text_features.pooler_output
                else:
                    text_features = text_features[0]
            
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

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
            if hasattr(outputs, 'image_embeds'):
                outputs = outputs.image_embeds
            elif not isinstance(outputs, torch.Tensor):
                if hasattr(outputs, 'pooler_output'):
                    outputs = outputs.pooler_output
                else:
                    outputs = outputs[0]
                    
            img_feats = outputs / outputs.norm(dim=-1, keepdim=True)
            
            # Similarity
            similarity = (img_feats @ self.text_features.T).softmax(dim=-1)
            p_indoor = similarity[0][0].item() # 0 is "indoor"
            
            # Confidence score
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
        load_kwargs = _offline_kwargs()
        self.model = AutoModel.from_pretrained(model_name, **load_kwargs).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(model_name, **load_kwargs)
        
        self.prompts = ["indoor soundscape", "outdoor soundscape"]
        inputs = self.processor(text=self.prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs.to(self.device))
            if hasattr(text_features, 'text_embeds'):
                text_features = text_features.text_embeds
            elif not isinstance(text_features, torch.Tensor):
                if hasattr(text_features, 'pooler_output'):
                    text_features = text_features.pooler_output
                else:
                    text_features = text_features[0]
                
            self.text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    def predict(self, audio_chunk: np.ndarray, sr: int) -> dict:
        """
        Returns:
            p_indoor: float 0-1
            embedding: np.ndarray
        """
        import librosa
        if sr != 48000:
            audio_chunk = librosa.resample(audio_chunk, orig_sr=sr, target_sr=48000)
            sr = 48000
            
        # Process audio input
        inputs = self.processor(audio=audio_chunk, sampling_rate=sr, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.get_audio_features(**inputs)
            if hasattr(outputs, 'audio_embeds'):
                outputs = outputs.audio_embeds
            elif not isinstance(outputs, torch.Tensor):
                if hasattr(outputs, 'pooler_output'):
                    outputs = outputs.pooler_output
                else:
                    outputs = outputs[0]
                    
            audio_feats = outputs / outputs.norm(dim=-1, keepdim=True)
            
            similarity = (audio_feats @ self.text_features.T).softmax(dim=-1)
            p_indoor = similarity[0][0].item()
            
            confidence = similarity.max().item()

        return {
            "p_indoor_aud": p_indoor,
            "embedding": audio_feats.cpu().numpy().flatten(),
            "confidence": confidence
        }


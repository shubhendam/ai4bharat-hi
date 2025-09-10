# pip install torch torchaudio onnxruntime transformers numpy
# Hindi-only ASR Model - Optimized for Hindi speech recognition

import torch
import os
import numpy as np
import json
import onnxruntime as ort
from transformers import PretrainedConfig, PreTrainedModel

class HindiASRConfig(PretrainedConfig):
    model_type = "hindi_asr"
    
    def __init__(self, model_folder: str = "./", BLANK_ID: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.model_folder = model_folder
        self.BLANK_ID = BLANK_ID

class HindiASRModel(PreTrainedModel):
    config_class = HindiASRConfig

    def __init__(self, config):
        super().__init__(config)
        
        # Load only Hindi-specific model components
        self.models = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load preprocessor
        preprocessor_path = f'{config.model_folder}/assets/preprocessor.ts'
        self.models['preprocessor'] = torch.jit.load(preprocessor_path, map_location=self.device)
        
        # Load essential ONNX models for Hindi
        onnx_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
        
        # Core models
        self.models['encoder'] = ort.InferenceSession(f'{config.model_folder}/assets/encoder.onnx', providers=onnx_providers)
        self.models['ctc_decoder'] = ort.InferenceSession(f'{config.model_folder}/assets/ctc_decoder.onnx', providers=onnx_providers)
        
        # Hindi-specific output layer
        self.models['joint_post_net_hi'] = ort.InferenceSession(f'{config.model_folder}/assets/joint_post_net_hi.onnx', providers=onnx_providers)

        # Load vocabulary and language masks
        with open(f'{config.model_folder}/assets/vocab.json', 'r', encoding='utf-8') as reader:
            self.vocab = json.load(reader)
        
        with open(f'{config.model_folder}/assets/language_masks.json', 'r', encoding='utf-8') as reader:
            self.language_masks = json.load(reader)
        
        print("Hindi ASR Model loaded successfully!")
        print(f"Hindi vocabulary size: {len(self.vocab['hi'])}")
    
    def transcribe_hindi_audio(self, wav):
        """
        Main function to transcribe Hindi audio to text
        Args:
            wav: Audio tensor (1D or 2D) at 16kHz sample rate
        Returns:
            str: Transcribed Hindi text
        """
        # Ensure audio is in correct format
        if wav.dim() == 2:
            wav = torch.mean(wav, dim=0, keepdim=True)  # Convert stereo to mono
        elif wav.dim() == 1:
            wav = wav.unsqueeze(0)  # Add batch dimension
            
        # Step 1: Preprocess audio
        audio_signal, length = self.models['preprocessor'](
            input_signal=wav.to(self.device), 
            length=torch.tensor([wav.shape[-1]]).to(self.device)
        )
        
        # Step 2: Encode audio
        encoder_outputs, encoded_lengths = self.models['encoder'].run(
            ['outputs', 'encoded_lengths'], 
            {'audio_signal': audio_signal.cpu().numpy(), 'length': length.cpu().numpy()}
        )
        
        # Step 3: CTC decode for Hindi
        logprobs = self.models['ctc_decoder'].run(
            ['logprobs'], 
            {'encoder_output': encoder_outputs}
        )[0]
        
        # Step 4: Apply Hindi language mask
        hindi_mask = self.language_masks['hi']
        logprobs_masked = torch.from_numpy(logprobs[:, :, hindi_mask]).log_softmax(dim=-1)

        # Step 5: Get best path
        indices = torch.argmax(logprobs_masked[0], dim=-1)
        collapsed_indices = torch.unique_consecutive(indices, dim=-1)

        # Step 6: Convert to text
        hindi_text = ''.join([
            self.vocab['hi'][x] for x in collapsed_indices 
            if x != self.config.BLANK_ID
        ]).replace('▁', ' ').strip()
        
        return hindi_text
    
    @classmethod
    def from_folder(cls, folder_path):
        """Load model from local folder"""
        config = HindiASRConfig(model_folder=folder_path)
        return cls(config)
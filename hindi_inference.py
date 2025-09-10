#!/usr/bin/env python3
"""
Hindi ASR Inference Script
Usage: python hindi_inference.py [audio_file_path]

Dependencies to install:
pip install torch torchaudio onnxruntime transformers numpy
"""

import torch
import torchaudio
import sys
import os
from hindi_asr_model import HindiASRModel

def transcribe_hindi_audio(audio_file_path, model_folder="./"):
    """
    Transcribe Hindi audio file to text
    
    Args:
        audio_file_path (str): Path to audio file (.wav, .flac, .mp3, etc.)
        model_folder (str): Path to folder containing model files
    
    Returns:
        str: Transcribed Hindi text
    """
    
    print(f"Loading Hindi ASR model from: {model_folder}")
    model = HindiASRModel.from_folder(model_folder)
    
    print(f"Loading audio file: {audio_file_path}")
    # Load audio file
    wav, sr = torchaudio.load(audio_file_path)
    
    # Convert to mono if stereo
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    
    # Resample to 16kHz if needed (model expects 16kHz)
    target_sample_rate = 16000
    if sr != target_sample_rate:
        print(f"Resampling from {sr}Hz to {target_sample_rate}Hz...")
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sample_rate)
        wav = resampler(wav)
    
    print("Transcribing audio...")
    # Transcribe audio
    transcription = model.transcribe_hindi_audio(wav)
    
    return transcription

def main():
    """Main function for command line usage"""
    
    if len(sys.argv) != 2:
        print("Usage: python hindi_inference.py <audio_file_path>")
        print("Example: python hindi_inference.py audio.wav")
        return
    
    audio_file_path = sys.argv[1]
    
    if not os.path.exists(audio_file_path):
        print(f"Error: Audio file '{audio_file_path}' not found!")
        return
    
    try:
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Transcribe the audio
        result = transcribe_hindi_audio(audio_file_path, model_folder=script_dir)
        
        print("\n" + "="*50)
        print("HINDI TRANSCRIPTION:")
        print("="*50)
        print(result)
        print("="*50)
        
    except Exception as e:
        print(f"Error during transcription: {str(e)}")
        print("Make sure you have installed all dependencies:")
        print("pip install torch torchaudio onnxruntime transformers numpy")

if __name__ == "__main__":
    main()

# Alternative: Direct usage in Python code
"""
Example usage in your Python code:

from hindi_inference import transcribe_hindi_audio

# Transcribe a Hindi audio file
result = transcribe_hindi_audio("my_hindi_audio.wav")
print("Transcription:", result)
"""
import os # work with files and folders
import shutil # copy files
import tempfile # create a temp file on the server ans delete it after that
import torch
import torchaudio # audio processing library
import soundfile as sf 
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from complex_model import DeepComplexUNet

# Global variables for model and device
model = None
device = torch.device("cpu")
MODEL_PATH = "complex_checkpoints/dcunet_epoch_120.pth"
 # do the setup before the server starts, after server stops cleanup, so the model load once and not every time , handle multiple requenst; no need to load model each time ; just make it run once
 #its fastapis lifespan. loden model for a while, keep the model in the memory for a while
 # everything witten befor yield is preperation ; agter yiled it says server , i prepared now start serving request
 #fast API resume execution after yield
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    
    if not os.path.exists(MODEL_PATH):
        print(f"WARNING: Model file not found at {MODEL_PATH}. API will run, but /denoise requests will fail until model checkpoint is set up.")
    else:
        # Load the U-Net model
        try:
            model = DeepComplexUNet(n_channels=1)
            checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            model.eval()
            print("Model loaded successfully into memory.")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            
    yield
    print("Shutting down API server...")

app = FastAPI(
    title="Noise Suppression API",
    description="Denoise audio files using Deep Complex U-Net model",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def process_audio(input_wav_path: str, output_wav_path: str):
    if model is None:
        raise ValueError("Model is not loaded.")
        
    target_sr = 16000
    n_fft = 512
    hop_length = 256
    
    # Read audio file
    audio_data, sr = sf.read(input_wav_path)
    
    # Convert stereo to mono if needed
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)
        
    noisy_waveform = torch.FloatTensor(audio_data).unsqueeze(0)
    
    # Peak normalization: matches training distribution
    max_amp = torch.max(torch.abs(noisy_waveform)) + 1e-8
    noisy_waveform = noisy_waveform / max_amp
    
    # Resample to 16kHz if necessary
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        noisy_waveform = resampler(noisy_waveform)
        
    # Audio Spectrogram transforms
    stft = torchaudio.transforms.Spectrogram(
        n_fft=n_fft, hop_length=hop_length, power=None, normalized=True 
    )
    istft = torchaudio.transforms.InverseSpectrogram(
        n_fft=n_fft, hop_length=hop_length, normalized=True
    )
    
    # Compute STFT
    complex_spectrogram = stft(noisy_waveform)
    normalize_factor = torch.max(torch.abs(complex_spectrogram)) + 1e-8
    mix_real = (complex_spectrogram.real / normalize_factor).unsqueeze(0)
    mix_imag = (complex_spectrogram.imag / normalize_factor).unsqueeze(0)
    
    # Predict Complex Mask
    with torch.no_grad():
        mask_real, mask_imag = model(mix_real, mix_imag)
        
    # Apply Complex Ratio Mask to the mixture
    pred_clean_real = mask_real * mix_real - mask_imag * mix_imag
    pred_clean_imag = mask_real * mix_imag + mask_imag * mix_real
    
    # Denormalize
    pred_clean_real = pred_clean_real.squeeze(0) * normalize_factor
    pred_clean_imag = pred_clean_imag.squeeze(0) * normalize_factor
    
    # Recombine complex numbers and apply inverse STFT
    cleaned_complex = torch.complex(pred_clean_real, pred_clean_imag)
    cleaned_waveform = istft(cleaned_complex).squeeze(0).numpy()
    
    # Restore original volume scaling
    cleaned_waveform = cleaned_waveform * max_amp.numpy()
    
    # Save output wave file
    sf.write(output_wav_path, cleaned_waveform, target_sr)

@app.post("/denoise", response_class=FileResponse)
async def denoise_audio(file: UploadFile = File(...)):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded on server. Please check server logs.")
        
    # Check file extension
    if not file.filename.lower().endswith(('.wav', '.mp3', '.ogg', '.flac')):
        raise HTTPException(status_code=400, detail="Only audio files (.wav, .mp3, .ogg, .flac) are supported.")
        
    # Create temporary files for processing
    suffix = os.path.splitext(file.filename)[1]
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_in:
        temp_in_path = temp_in.name
        # Copy uploaded file binary content to temp file
        shutil.copyfileobj(file.file, temp_in)
        
    temp_out_path = tempfile.mktemp(suffix=".wav")
    
    try:
        # Run the model logic
        process_audio(temp_in_path, temp_out_path)
        
        # Return clean file and clean up temp files afterwards
        return FileResponse(
            path=temp_out_path, 
            media_type="audio/wav", 
            filename=f"clean_{os.path.basename(file.filename)}"
        )
    except Exception as e:
        # Cleanup output files on failure
        if os.path.exists(temp_out_path):
            os.remove(temp_out_path)
        raise HTTPException(status_code=500, detail=f"Denoising failed: {str(e)}")
    finally:
        # Always delete the temporary input file
        if os.path.exists(temp_in_path):
            os.remove(temp_in_path)

@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Deep Complex U-Net Noise Suppression API",
        "status": "ready" if model is not None else "model_missing",
        "model_path": MODEL_PATH
    }

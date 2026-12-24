import { Component, signal, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient } from '@angular/common/http';

@Component({
  selector: 'app-root',
  imports: [CommonModule],
  template: `
    <div class="glass-panel">
      <!-- Header -->
      <header style="text-align: center; margin-bottom: 2.5rem;">
        <span style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.15em; color: #60a5fa; background: rgba(59, 130, 246, 0.1); padding: 0.4rem 1rem; border-radius: 9999px;">
          AI Audio Enhancement
        </span>
        <h1 style="font-size: 2.25rem; font-weight: 800; margin-top: 1rem; margin-bottom: 0.5rem; background: linear-gradient(to right, #ffffff, #94a3b8); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
          Deep Complex U-Net
        </h1>
        <p style="font-size: 1rem; color: #94a3b8; font-weight: 300;">
          Denoise your speech and suppress background wind and noise instantly
        </p>
      </header>

      <!-- Step 1: Upload File -->
      <section *ngIf="!selectedFile() && !isProcessing() && !cleanAudioUrl()">
        <div 
          class="dropzone"
          [class.active]="dragOver()"
          (dragover)="onDragOver($event)"
          (dragleave)="onDragLeave()"
          (drop)="onDrop($event)"
          (click)="fileInput.click()">
          
          <input 
            #fileInput 
            type="file" 
            accept=".wav,.mp3,.ogg,.flac" 
            style="display: none;" 
            (change)="onFileSelected($event)">
            
          <div class="dropzone-icon">
            <svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
              <path stroke-linecap="round" stroke-linejoin="round" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
            </svg>
          </div>
          <h3 style="font-size: 1.15rem; font-weight: 600; margin-bottom: 0.5rem;">Drag & drop your noisy audio here</h3>
          <p style="font-size: 0.875rem; color: #64748b;">Supports WAV, MP3, FLAC, OGG (Max 20MB)</p>
          <span style="margin-top: 1.5rem; font-size: 0.875rem; color: #3b82f6; font-weight: 600; text-decoration: underline;">Or browse files</span>
        </div>
      </section>

      <!-- Step 2: File Selected, Ready to Denoise -->
      <section *ngIf="selectedFile() && !isProcessing() && !cleanAudioUrl()">
        <div class="audio-card" style="margin-bottom: 1.5rem;">
          <div style="display: flex; align-items: center; gap: 1rem; width: 100%;">
            <div style="background: rgba(59, 130, 246, 0.15); padding: 0.75rem; border-radius: 12px; color: #3b82f6;">
              <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                <path stroke-linecap="round" stroke-linejoin="round" d="M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zM9 10l12-3" />
              </svg>
            </div>
            <div style="flex-grow: 1; min-width: 0;">
              <h4 style="font-size: 0.95rem; font-weight: 600; text-overflow: ellipsis; overflow: hidden; white-space: nowrap;">
                {{ selectedFile()?.name }}
              </h4>
              <p style="font-size: 0.8rem; color: #64748b; margin-top: 0.15rem;">
                {{ getFormattedFileSize(selectedFile()?.size) }}
              </p>
            </div>
          </div>
          <div style="margin-top: 1.25rem;">
            <p style="font-size: 0.75rem; text-transform: uppercase; font-weight: 600; color: #64748b; letter-spacing: 0.05em; margin-bottom: 0.5rem;">
              Original Audio Preview
            </p>
            <audio *ngIf="noisyAudioUrl()" [src]="noisyAudioUrl()" controls></audio>
          </div>
        </div>

        <div style="display: flex; gap: 1rem;">
          <button class="btn btn-secondary" style="flex: 1;" (click)="reset()">Cancel</button>
          <button class="btn btn-primary" style="flex: 2;" (click)="denoiseAudio()">Enhance Audio</button>
        </div>
      </section>

      <!-- Step 3: Loading State -->
      <section *ngIf="isProcessing()" style="text-align: center; padding: 2rem 0;">
        <span class="pulser"></span>
        <h3 class="pulsate-text" style="font-size: 1.25rem; font-weight: 600; margin-bottom: 0.5rem;">Enhancing audio...</h3>
        <p style="font-size: 0.875rem; color: #64748b; max-width: 320px; margin: 0 auto;">
          The Deep Complex U-Net model is predicting the complex ratio mask to extract voice frequencies. Please wait.
        </p>
      </section>

      <!-- Step 4: Results -->
      <section *ngIf="cleanAudioUrl()">
        <div class="audio-grid">
          <!-- Before Card -->
          <div class="audio-card">
            <span style="font-size: 0.75rem; font-weight: 700; color: #ef4444; text-transform: uppercase; letter-spacing: 0.05em;">
              Noisy Input
            </span>
            <p style="font-size: 0.875rem; color: #94a3b8; margin: 0.5rem 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
              {{ selectedFile()?.name }}
            </p>
            <audio *ngIf="noisyAudioUrl()" [src]="noisyAudioUrl()" controls></audio>
          </div>

          <!-- After Card -->
          <div class="audio-card" style="box-shadow: 0 0 15px rgba(59, 130, 246, 0.15); border-color: rgba(59, 130, 246, 0.2);">
            <span style="font-size: 0.75rem; font-weight: 700; color: #10b981; text-transform: uppercase; letter-spacing: 0.05em;">
              Denoised Output
            </span>
            <p style="font-size: 0.875rem; color: #94a3b8; margin: 0.5rem 0;">
              clean_{{ selectedFile()?.name }}
            </p>
            <audio *ngIf="cleanAudioUrl()" [src]="cleanAudioUrl()" controls></audio>
          </div>
        </div>

        <div style="display: flex; gap: 1rem; flex-direction: column;">
          <a [href]="cleanAudioUrl()" [download]="'clean_' + selectedFile()?.name" class="btn btn-primary">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" style="margin-right: 0.5rem;">
              <path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
            </svg>
            Download Enhanced Audio
          </a>
          <button class="btn btn-secondary" (click)="reset()">Denoise Another File</button>
        </div>
      </section>

      <!-- Error Toast -->
      <div *ngIf="errorMessage()" style="margin-top: 1.5rem; background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.2); border-radius: 12px; padding: 1rem; display: flex; align-items: flex-start; gap: 0.75rem;">
        <span style="color: #ef4444; font-size: 1.25rem; line-height: 1;">⚠️</span>
        <div style="flex-grow: 1;">
          <h4 style="font-size: 0.875rem; font-weight: 600; color: #ef4444; margin-bottom: 0.25rem;">Server Error</h4>
          <p style="font-size: 0.8rem; color: #f87171;">{{ errorMessage() }}</p>
        </div>
        <button (click)="errorMessage.set(null)" style="background: transparent; border: none; color: #f87171; cursor: pointer; font-size: 1rem;">×</button>
      </div>

    </div>
  `,
  styles: [],
})
export class App {
  private readonly http = inject(HttpClient);

  // States
  protected readonly selectedFile = signal<File | null>(null);
  protected readonly noisyAudioUrl = signal<string | null>(null);
  protected readonly cleanAudioUrl = signal<string | null>(null);
  protected readonly isProcessing = signal<boolean>(false);
  protected readonly dragOver = signal<boolean>(false);
  protected readonly errorMessage = signal<string | null>(null);

  // Denoise API URL
  private readonly apiUrl = 'http://127.0.0.1:8000/denoise';

  onFileSelected(event: any) {
    const file = event.target.files?.[0];
    if (file) {
      this.handleFile(file);
    }
  }

  onDragOver(event: DragEvent) {
    event.preventDefault();
    this.dragOver.set(true);
  }

  onDragLeave() {
    this.dragOver.set(false);
  }

  onDrop(event: DragEvent) {
    event.preventDefault();
    this.dragOver.set(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      this.handleFile(file);
    }
  }

  private handleFile(file: File) {
    this.errorMessage.set(null);
    if (!file.type.startsWith('audio/') && !file.name.endsWith('.wav') && !file.name.endsWith('.mp3')) {
      this.errorMessage.set('Please select an audio file (e.g. WAV, MP3, FLAC).');
      return;
    }
    
    // Revoke previous URLs to avoid memory leaks
    const currentNoisyUrl = this.noisyAudioUrl();
    if (currentNoisyUrl) {
      URL.revokeObjectURL(currentNoisyUrl);
    }

    const currentCleanUrl = this.cleanAudioUrl();
    if (currentCleanUrl) {
      URL.revokeObjectURL(currentCleanUrl);
    }
    
    this.selectedFile.set(file);
    this.cleanAudioUrl.set(null);
    const objectUrl = URL.createObjectURL(file);
    this.noisyAudioUrl.set(objectUrl);
  }

  denoiseAudio() {
    const file = this.selectedFile();
    if (!file) return;

    this.isProcessing.set(true);
    this.errorMessage.set(null);

    const formData = new FormData();
    formData.append('file', file, file.name);

    this.http.post(this.apiUrl, formData, { responseType: 'blob' }).subscribe({
      next: (blob) => {
        const previousCleanUrl = this.cleanAudioUrl();
        if (previousCleanUrl) {
          URL.revokeObjectURL(previousCleanUrl);
        }

        const audioBlob = blob.type ? blob : new Blob([blob], { type: 'audio/wav' });
        const blobUrl = URL.createObjectURL(audioBlob);
        this.cleanAudioUrl.set(blobUrl);
        this.isProcessing.set(false);
      },
      error: (err) => {
        console.error('Error enhancing audio:', err);
        this.isProcessing.set(false);
        this.errorMessage.set(
          'Failed to connect to the backend server or the model failed to process this file. Please make sure the FastAPI server is running on http://127.0.0.1:8000.'
        );
      }
    });
  }

  reset() {
    // Clean up created URLs to release memory
    const noisyUrlStr = this.noisyAudioUrl();
    if (noisyUrlStr) URL.revokeObjectURL(noisyUrlStr);
    
    const cleanUrlStr = this.cleanAudioUrl();
    if (cleanUrlStr) URL.revokeObjectURL(cleanUrlStr);

    this.selectedFile.set(null);
    this.noisyAudioUrl.set(null);
    this.cleanAudioUrl.set(null);
    this.isProcessing.set(false);
    this.errorMessage.set(null);
  }

  getFormattedFileSize(bytes: number | undefined): string {
    if (bytes === undefined) return '0 Bytes';
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  }
}

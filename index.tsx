import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI, Modality } from "@google/genai";

// --- START OF AUDIO DECODING UTILITIES ---

/**
 * Decodes a base64 string into a Uint8Array.
 * @param base64 The base64 string.
 * @returns The decoded Uint8Array.
 */
function decode(base64: string): Uint8Array {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

/**
 * Decodes raw PCM audio data into an AudioBuffer.
 * @param data The raw audio data as a Uint8Array.
 * @param ctx The AudioContext.
 * @param sampleRate The sample rate of the audio.
 * @param numChannels The number of audio channels.
 * @returns A promise that resolves to an AudioBuffer.
 */
async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

/**
 * Converts an AudioBuffer to a WAV Blob.
 * @param buffer The AudioBuffer to convert.
 * @returns A Blob representing the WAV file.
 */
function bufferToWave(buffer: AudioBuffer): Blob {
  const numOfChan = buffer.numberOfChannels;
  const length = buffer.length * numOfChan * 2 + 44;
  const bufferArr = new ArrayBuffer(length);
  const view = new DataView(bufferArr);
  const channels = [];
  let i;
  let sample;
  let offset = 0;
  let pos = 0;

  // write WAVE header
  setUint32(0x46464952); // "RIFF"
  setUint32(length - 8); // file length - 8
  setUint32(0x45564157); // "WAVE"

  setUint32(0x20746d66); // "fmt " chunk
  setUint32(16); // length = 16
  setUint16(1); // PCM (uncompressed)
  setUint16(numOfChan);
  setUint32(buffer.sampleRate);
  setUint32(buffer.sampleRate * 2 * numOfChan); // avg. bytes/sec
  setUint16(numOfChan * 2); // block-align
  setUint16(16); // 16-bit
  setUint32(0x61746164); // "data" - chunk
  setUint32(length - pos - 4); // chunk length

  for (i = 0; i < buffer.numberOfChannels; i++) {
    channels.push(buffer.getChannelData(i));
  }

  while (pos < length) {
    for (i = 0; i < numOfChan; i++) {
      sample = Math.max(-1, Math.min(1, channels[i][offset]));
      sample = (0.5 + sample < 0 ? sample * 32768 : sample * 32767) | 0;
      view.setInt16(pos, sample, true);
      pos += 2;
    }
    offset++;
  }

  return new Blob([view], { type: 'audio/wav' });

  function setUint16(data: number) {
    view.setUint16(pos, data, true);
    pos += 2;
  }

  function setUint32(data: number) {
    view.setUint32(pos, data, true);
    pos += 4;
  }
}

// --- END OF AUDIO DECODING UTILITIES ---

const VOICE_CONFIGS = {
  'man': { voiceName: 'Fenrir', instruction: 'Say' },
  'woman': { voiceName: 'Kore', instruction: 'Say' },
  'elderly-man': { voiceName: 'Charon', instruction: 'Say' },
  'elderly-woman': { voiceName: 'Zephyr', instruction: 'Say' },
  'boy-6': { voiceName: 'Puck', instruction: 'Say in the clear, high-pitched voice of a friendly 6-year-old boy' },
  'girl-6': { voiceName: 'Kore', instruction: 'Say in the clear, high-pitched voice of a friendly 6-year-old girl' },
  'teenager': { voiceName: 'Puck', instruction: 'Say in the voice of a friendly teenager' },
};

type VoiceKey = keyof typeof VOICE_CONFIGS;

const VOICE_LABELS: Record<VoiceKey, string> = {
  'man': 'មនុស្សប្រុស',
  'woman': 'មនុស្សស្រី',
  'elderly-man': 'មនុស្សចាស់ប្រុស',
  'elderly-woman': 'មនុស្សចាស់ស្រី',
  'boy-6': 'ក្មេងប្រុស',
  'girl-6': 'ក្មេងស្រី',
  'teenager': 'ភេទទី3',
};

const EMOTIONS = ['neutral', 'happy', 'excited', 'sad', 'crying', 'angry', 'very angry', 'fierce', 'gentle', 'upset', 'tense', 'singing'] as const;
type Emotion = typeof EMOTIONS[number];

const EMOTION_LABELS: Record<Emotion, string> = {
  'neutral': 'ធម្មតា',
  'angry': 'ខឹង',
  'happy': 'រីករាយ',
  'crying': 'យំ',
  'sad': 'សោកសៅ',
  'very angry': 'ខឹងខ្លាំង',
  'fierce': 'កាច',
  'excited': 'រំភើប',
  'gentle': 'សុភាព',
  'upset': 'អាក់អន់ចិត្ត',
  'tense': 'តានតឹង',
  'singing': 'ច្រៀង',
};

// --- START OF SVG ICONS ---

const VoiceIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/>
  </svg>
);

const EmotionIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><line x1="9" x2="9.01" y1="9" y2="9"/><line x1="15" x2="15.01" y1="9" y2="9"/>
  </svg>
);

const SpeedIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="m12 12-2-5 2-5 2 5 2 5-4 0zM7 21l-4-4 4-4M17 21l4-4-4-4"/>
  </svg>
);

const TextIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
    <path d="M17 6.1H3"/><path d="M21 12.1H3"/><path d="M15.1 18.1H3"/>
  </svg>
);

const DownloadIcon = () => (
  <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>
  </svg>
);

// --- END OF SVG ICONS ---

const App = () => {
  const [text, setText] = useState('Hello! Welcome to the text-to-speech generator.');
  const [selectedVoice, setSelectedVoice] = useState<VoiceKey>('woman');
  const [selectedEmotion, setSelectedEmotion] = useState<Emotion>('neutral');
  const [selectedSpeed, setSelectedSpeed] = useState<number>(1);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleGenerateSpeech = async () => {
    if (!text.trim()) {
      setError('Please enter some text to generate speech.');
      return;
    }

    setIsLoading(true);
    setError(null);
    setAudioUrl(null);

    try {
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const voiceConfig = VOICE_CONFIGS[selectedVoice];
      
      const emotionMap: Record<Emotion, string> = {
        'neutral': '',
        'happy': 'cheerfully',
        'excited': 'with excitement',
        'sad': 'sadly',
        'crying': 'as if crying',
        'angry': 'angrily',
        'very angry': 'furiously',
        'fierce': 'fiercely',
        'gentle': 'gently',
        'upset': 'in an upset tone',
        'tense': 'with a tense voice',
        'singing': ''
      };

      let emotionInstruction = emotionMap[selectedEmotion];
      
      let speedInstruction = '';
      if (selectedSpeed !== 1) {
        speedInstruction = ` at ${selectedSpeed.toFixed(1)}x speed`;
      }

      let mainInstruction = voiceConfig.instruction;
      if (selectedEmotion === 'singing') {
          mainInstruction = mainInstruction.replace(/^Say/i, 'Sing');
      } else if (emotionInstruction && mainInstruction === 'Say') {
          mainInstruction = `Say ${emotionInstruction}`;
          emotionInstruction = '';
      } else if (emotionInstruction) {
          emotionInstruction = `, ${emotionInstruction}`;
      }

      const prompt = `${mainInstruction}${emotionInstruction}${speedInstruction}: ${text}`;

      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: [{ parts: [{ text: prompt }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: voiceConfig.voiceName },
            },
          },
        },
      });

      const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;

      if (base64Audio) {
        const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
        const decodedBytes = decode(base64Audio);
        const audioBuffer = await decodeAudioData(decodedBytes, audioContext, 24000, 1);
        const wavBlob = bufferToWave(audioBuffer);
        const url = URL.createObjectURL(wavBlob);
        setAudioUrl(url);
      } else {
        throw new Error('No audio data received from the API.');
      }
    } catch (err) {
      console.error(err);
      setError(err instanceof Error ? err.message : 'An unknown error occurred.');
    } finally {
      setIsLoading(false);
    }
  };
  
  const handleDownload = () => {
    if (!audioUrl) return;
    const a = document.createElement('a');
    a.href = audioUrl;
    a.download = 'generated_speech.wav';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  };

  return (
    <div className="container">
      <header>
        <h1>AI - បញ្ចូលសំឡេង</h1>
        <p>Craft realistic voiceovers in seconds. Choose a voice, an emotion, and generate high-quality audio.</p>
      </header>
      <main>
        <div className="form-group voice-selection-group">
          <label><VoiceIcon /> ជ្រើសរើសសំឡេង</label>
          <div className="options-grid" role="radiogroup" aria-label="ជ្រើសរើសសំឡេង">
            {(Object.keys(VOICE_CONFIGS) as VoiceKey[]).map((key) => (
              <button
                key={key}
                type="button"
                className={`option-button voice-option ${selectedVoice === key ? 'active' : ''}`}
                onClick={() => !isLoading && setSelectedVoice(key)}
                disabled={isLoading}
                role="radio"
                aria-checked={selectedVoice === key}
              >
                {VOICE_LABELS[key]}
              </button>
            ))}
          </div>
        </div>
        <div className="form-group emotion-selection-group">
          <label><EmotionIcon /> ជ្រើសរើសអារម្មណ៍</label>
          <div className="options-grid" role="radiogroup" aria-label="ជ្រើសរើសអារម្មណ៍">
            {EMOTIONS.map((emotion) => (
              <button
                key={emotion}
                type="button"
                className={`option-button emotion-option ${selectedEmotion === emotion ? 'active' : ''}`}
                onClick={() => !isLoading && setSelectedEmotion(emotion)}
                disabled={isLoading}
                role="radio"
                aria-checked={selectedEmotion === emotion}
              >
                {EMOTION_LABELS[emotion]}
              </button>
            ))}
          </div>
        </div>
        <div className="form-group speed-selection-group">
          <label htmlFor="speed-select">
            <SpeedIcon /> កំណត់ល្បឿនសំឡេង (<span className="speed-value">{selectedSpeed.toFixed(1)}x</span>)
          </label>
          <input
            type="range"
            id="speed-select"
            min="0.5"
            max="1.5"
            step="0.1"
            value={selectedSpeed}
            onChange={(e) => setSelectedSpeed(e.target.valueAsNumber)}
            disabled={isLoading}
            aria-label="កំណត់ល្បឿនសំឡេង"
          />
        </div>
        <div className="form-group">
          <label htmlFor="text-input"><TextIcon /> Enter your text</label>
          <textarea
            id="text-input"
            rows={5}
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Type here..."
            disabled={isLoading}
            aria-label="Text input for speech generation"
          />
        </div>
        <button className="generate-button" onClick={handleGenerateSpeech} disabled={isLoading}>
          {isLoading ? (
            <>
              <div className="spinner" aria-hidden="true"></div>
              <span>Generating Audio...</span>
            </>
          ) : (
            'Generate Speech'
          )}
        </button>

        {error && (
          <div className="error-message" role="alert">
            <p><strong>Error:</strong> {error}</p>
          </div>
        )}

        {audioUrl && (
          <div className="audio-result">
            <audio controls src={audioUrl} aria-label="Generated audio player">
              Your browser does not support the audio element.
            </audio>
            <button className="download-button" onClick={handleDownload} aria-label="Download generated audio">
              <DownloadIcon />
              <span>Download</span>
            </button>
          </div>
        )}
      </main>
    </div>
  );
};

const container = document.getElementById('root');
const root = createRoot(container!);
root.render(<App />);
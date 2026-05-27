import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  Play, Pause, RotateCcw,
  CloudRain, BookOpen, Waves, Cloud,
  Calendar, Sparkles, Brain,
  X, Clock, Lightbulb, ArrowRight,
  Upload, FileText, Send, Zap,
  TreePine, MessageCircle, Eye, Layers, Loader2, Settings, Key,
  ChevronDown,
} from 'lucide-react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import * as pdfjsLib from 'pdfjs-dist';
import pdfjsWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfjsWorkerUrl;

/** Extract all text from a PDF file */
async function extractTextFromPDF(file: File): Promise<string> {
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
  const pages: string[] = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    const strings = content.items
      .filter((item: any) => 'str' in item)
      .map((item: any) => item.str);
    pages.push(strings.join(' '));
  }
  return pages.join('\n\n');
}

/* ═════════════════════════════════════════════
   GEMINI API
   ═════════════════════════════════════════════ */
const MODE_PROMPTS: Record<string, string> = {
  essence: `You are a master summarizer. Distill the following text into its core essence. 
  For short texts, provide 2-3 crisp sentences. 
  For long documents, provide a substantial "Executive Summary" paragraph that captures the foundational narrative, followed by a "Unified Thesis" statement. 
  Maintain extreme clarity and professional tone. Output direct markdown.`,

  signals: `You are an expert note-taker. Extract ALL the key points from the following text as a clean, well-organized bullet-point list. 
  Use "•" as the primary bullet character. 
  Cover the ENTIRE document thoroughly, from the first page to the last. 
  Group related points under bolded H3 sub-headings based on themes. 
  If the text is long, ensure you capture specialized terminology and crucial data points. 
  Output strictly in structured Markdown.`,

  birdseye: `You are a brilliant academic analyst. Write a comprehensive, multi-layered summary of the following text. 
  For large documents, provide at least 5-7 detailed paragraphs covering the Introduction, Core Arguments, Supporting Evidence, and Conclusion. 
  Ensure smooth transitions and a cohesive narrative. 
  Do not miss any major section of the original material. 
  Output strictly in professional Markdown.`,

  firstlight: `You are the world's best teacher explaining complex material to a curious student. 
  Use simple language, vivid analogies, and relatable examples to explain the entire text. 
  Break it into logical sections with clear headings. 
  Make it engaging, encouraging, and easy to visualize. 
  Ensure no core concept is left behind, even the technical ones. 
  Output in clean Markdown.`,

  blueprint: `You are a high-level educational strategist. Create a structured Study Roadmap for the following material. 
  Identify:
  1. Primary Learning Objectives
  2. Hierarchy of Concepts (from foundational to advanced)
  3. A step-by-step study sequence
  4. 3-5 critical "Concept Check" questions to test mastery.
  Ensure the roadmap spans the depth of the entire document. 
  Output in professional, structured Markdown with clear headings and lists.`,

  neuralweb: `You are a knowledge architect. Create a detailed mind map of the following text using this exact ASCII format:

◉  MAIN TOPIC
├── Branch 1
│   ├── Sub-point 1a
│   └── Sub-point 1b
├── Branch 2
│   ├── Sub-point 2a
│   └── Sub-point 2b
└── Branch 3
    └── Sub-point 3a

Cover the MAJOR themes from the document. Use proper tree characters (├──, └──, │). Each branch should represent a major concept.`,
};

interface ApiKeys {
  gemini: string;
  openai: string;
  openrouter: string;
  nvidia: string;
  localUrl: string;
  localModel: string;
}

async function callAI(
  apiKey: string,
  provider: 'gemini' | 'openai' | 'openrouter' | 'nvidia' | 'local',
  systemPrompt: string,
  userContent: string,
  conversationHistory?: { role: string; text: string }[],
  modelId?: string,
  onUpdate?: (fullText: string) => void
): Promise<string> {
  let lastUpdate = 0;
  let updateTimeout: any = null;
  let latestContent = '';
  
  const notifyUpdate = (fullContent: string) => {
    latestContent = fullContent;
    if (!onUpdate) return;
    const now = Date.now();
    
    if (now - lastUpdate > 75) {
      onUpdate(latestContent);
      lastUpdate = now;
      if (updateTimeout) clearTimeout(updateTimeout);
      updateTimeout = null;
    } else if (!updateTimeout) {
      updateTimeout = setTimeout(() => {
        onUpdate(latestContent);
        lastUpdate = Date.now();
        updateTimeout = null;
      }, 75);
    }
  };

  if (provider === 'gemini') {
    const contents: any[] = [];
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        contents.push({
          role: msg.role === 'user' ? 'user' : 'model',
          parts: [{ text: msg.text }],
        });
      }
    } else {
      contents.push({
        role: 'user',
        parts: [{ text: `${systemPrompt}\n\n---\n\nHere is the text to process:\n\n${userContent}` }],
      });
    }

    const response = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse&key=${apiKey}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents,
          generationConfig: { temperature: 0.4, maxOutputTokens: 4096 },
        }),
      }
    );

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error?.message || `Gemini API error: ${response.status}`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Failed to get response reader');
    let fullContent = '';
    let buffer = '';
    const decoder = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (line.startsWith('data: ')) {
          try {
            const jsonStr = line.slice(6);
            if (jsonStr === '[DONE]') continue;
            const data = JSON.parse(jsonStr);
            const text = data.candidates?.[0]?.content?.parts?.[0]?.text || '';
            if (text) fullContent += text;
          } catch (e) {}
        }
      }
      notifyUpdate(fullContent);
    }
    if (updateTimeout) clearTimeout(updateTimeout);
    if (onUpdate) onUpdate(fullContent); // Final guaranteed flush
    return fullContent || 'No response generated.';
  } else if (provider === 'openai') {
    const messages: any[] = [{ role: 'system', content: systemPrompt }];
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push({ role: msg.role === 'user' ? 'user' : 'assistant', content: msg.text });
      }
    } else {
      messages.push({ role: 'user', content: userContent });
    }

    const response = await fetch('https://api.openai.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: 'gpt-4o-mini',
        messages,
        temperature: 0.4,
        stream: true,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error?.message || `OpenAI API error: ${response.status}`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Failed to get response reader');
    let fullContent = '';
    let buffer = '';
    const decoder = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (line.startsWith('data: ') && line !== 'data: [DONE]') {
          try {
            const data = JSON.parse(line.slice(6));
            const delta = data.choices[0]?.delta?.content || '';
            if (delta) fullContent += delta;
          } catch (e) {}
        }
      }
      notifyUpdate(fullContent);
    }
    if (updateTimeout) clearTimeout(updateTimeout);
    if (onUpdate) onUpdate(fullContent); // Final guaranteed flush
    return fullContent || 'No response generated.';

  } else if (provider === 'openrouter') {
    const messages: any[] = [{ role: 'system', content: systemPrompt }];
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push({ role: msg.role === 'user' ? 'user' : 'assistant', content: msg.text });
      }
    } else {
      messages.push({ role: 'user', content: userContent });
    }

    const response = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`,
        'HTTP-Referer': window.location.origin,
        'X-Title': 'Velorah Study Sanctuary',
      },
      body: JSON.stringify({
        model: modelId || 'google/gemma-2-9b-it:free',
        messages,
        temperature: 0.4,
        stream: true,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error?.message || `OpenRouter error: ${response.status}`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Failed to get response reader');
    let fullContent = '';
    let buffer = '';
    const decoder = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (line.startsWith('data: ') && line !== 'data: [DONE]') {
          try {
            const data = JSON.parse(line.slice(6));
            const delta = data.choices[0]?.delta?.content || '';
            if (delta) fullContent += delta;
          } catch (e) {}
        }
      }
      notifyUpdate(fullContent);
    }
    if (updateTimeout) clearTimeout(updateTimeout);
    if (onUpdate) onUpdate(fullContent); // Final guaranteed flush
    return fullContent || 'No response generated.';

  } else if (provider === 'nvidia') {
    const messages: any[] = [{ role: 'system', content: systemPrompt }];
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push({ role: msg.role === 'user' ? 'user' : 'assistant', content: msg.text });
      }
    } else {
      messages.push({ role: 'user', content: userContent });
    }

    const response = await fetch('/nv-api/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: (modelId || 'google/gemma-2-9b-it').replace('nvidia/', ''),
        messages,
        temperature: 0.2,
        top_p: 0.7,
        max_tokens: 4096, // Increased for long summaries
        stream: true,
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error?.message || `NVIDIA NIM error: ${response.status}`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Failed to get response reader');
    let fullContent = '';
    let buffer = '';
    const decoder = new TextDecoder();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (line.startsWith('data: ') && line !== 'data: [DONE]') {
          try {
            const data = JSON.parse(line.slice(6));
            const delta = data.choices[0]?.delta?.content || '';
            if (delta) fullContent += delta;
          } catch (e) {}
        }
      }
      notifyUpdate(fullContent);
    }
    if (updateTimeout) clearTimeout(updateTimeout);
    if (onUpdate) onUpdate(fullContent); // Final guaranteed flush
    return fullContent || 'No response generated.';
  } else if (provider === 'local') {
    const messages: any[] = [{ role: 'system', content: systemPrompt }];
    if (conversationHistory && conversationHistory.length > 0) {
      for (const msg of conversationHistory) {
        messages.push({ role: msg.role === 'user' ? 'user' : 'assistant', content: msg.text });
      }
    } else {
      messages.push({ role: 'user', content: userContent });
    }

    let url = 'http://127.0.0.1:11434';
    let model = 'llama3';
    try {
      const parsed = JSON.parse(apiKey);
      if (parsed.url) url = parsed.url;
      if (parsed.model) model = parsed.model;
    } catch (e) {
      // fallback to defaults if apiKey string is malformed or empty
    }
    
    const baseUrl = url.replace(/\/$/, '') || 'http://127.0.0.1:11434';
    // Use Vite dev proxy for Ollama default address to bypass CORS
    const isOllamaDefault = baseUrl.includes('127.0.0.1:11434') || baseUrl.includes('localhost:11434');
    const proxyBase = isOllamaDefault ? '/ollama-api' : baseUrl;
    // Use Ollama native /api/chat — faster than the /v1 OpenAI compat layer
    const endpoint = `${proxyBase}/api/chat`;

    const response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model,
        messages,
        stream: true,
        options: { temperature: 0.4, num_ctx: 4096 },
      }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err?.error?.message || `Local AI error: ${response.status}. Ensure CORS is enabled if using Ollama.`);
    }

    const reader = response.body?.getReader();
    if (!reader) throw new Error('Failed to get response reader');
    let fullContent = '';
    let buffer = '';
    const decoder = new TextDecoder();
    
    // LOCAL: render every token INSTANTLY — no throttle needed, local inference is naturally paced
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      // The last element might be incomplete
      buffer = lines.pop() || '';
      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const data = JSON.parse(line);
          const token = data.message?.content || '';
          if (token) {
            fullContent += token;
            if (onUpdate) onUpdate(fullContent);
          }
        } catch (e) {}
      }
    }
    
    if (updateTimeout) clearTimeout(updateTimeout);
    if (onUpdate) onUpdate(fullContent); // Final guaranteed flush
    return fullContent || 'No response generated.';
  }
  return 'No valid provider selected.';
}

/* ═════════════════════════════════════════════
   ATMOSPHERE DEFINITIONS
   ═════════════════════════════════════════════ */
interface Atmosphere {
  id: string;
  label: string;
  icon: React.ReactNode;
  video: string;
  accentHsl: string;
  mutedHsl: string;
}

const ATMOSPHERES: Atmosphere[] = [
  {
    id: 'clouds', label: 'Sanctuary', icon: <Cloud size={16} />,
    video: 'https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260314_131748_f2ca2a28-fed7-44c8-b9a9-bd9acdd5ec31.mp4',
    accentHsl: '201 100% 40%', mutedHsl: '240 4% 66%',
  },
  {
    id: 'rain', label: 'Night Rain', icon: <CloudRain size={16} />,
    video: 'https://cdn.pixabay.com/video/2024/10/27/238449_large.mp4',
    accentHsl: '195 85% 52%', mutedHsl: '200 14% 60%',
  },
  {
    id: 'library', label: 'Silent Archive', icon: <BookOpen size={16} />,
    video: 'https://cdn.pixabay.com/video/2015/09/27/846-140823862_large.mp4',
    accentHsl: '35 70% 50%', mutedHsl: '30 8% 58%',
  },
  {
    id: 'waves', label: 'Zen Horizon', icon: <Waves size={16} />,
    video: 'https://cdn.pixabay.com/video/2020/09/05/49131-459186455_large.mp4',
    accentHsl: '170 40% 45%', mutedHsl: '180 6% 56%',
  },
];

/* ═════════════════════════════════════════════
   INTELLIGENCE MODE DEFINITIONS
   ═════════════════════════════════════════════ */
interface IntelligenceMode {
  id: string;
  label: string;
  description: string;
  icon: React.ReactNode;
}

const INTELLIGENCE_MODES: IntelligenceMode[] = [
  { id: 'essence', label: 'The Essence', description: 'Capture the foundational signal', icon: <Zap size={14} /> },
  { id: 'signals', label: 'Signal Flares', description: 'Deep-dive bullet analysis', icon: <Sparkles size={14} /> },
  { id: 'birdseye', label: "Bird's Eye", description: 'Panoramic academic narrative', icon: <Eye size={14} /> },
  { id: 'firstlight', label: 'First Light', description: 'Explain like I am ten', icon: <Lightbulb size={14} /> },
  { id: 'blueprint', label: 'Study Blueprint', description: 'Strategic mastery roadmap', icon: <Layers size={14} /> },
  { id: 'neuralweb', label: 'Neural Web', description: 'Visual mapping of themes', icon: <TreePine size={14} /> },
  { id: 'oracle', label: 'The Oracle', description: 'Question the material deeply', icon: <MessageCircle size={14} /> },
];

/* ═════════════════════════════════════════════
   ORACLE THINKING LOADER
   ═════════════════════════════════════════════ */
const OracleThinkingLoader: React.FC<{ accentHsl: string; wordCount?: number }> = ({ accentHsl, wordCount }) => {
  const [stepIndex, setStepIndex] = useState(0);
  const wordsFormatted = wordCount ? `${(wordCount / 1000).toFixed(1).replace('.0', '')}k+` : 'heavy';
  const steps = [
    "Ingesting documents...",
    `Scanning ${wordsFormatted} words context...`,
    "Formulating neural response...",
    "Connecting concepts..."
  ];

  useEffect(() => {
    const timer = setInterval(() => {
      setStepIndex(prev => (prev + 1) % steps.length);
    }, 2500);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="flex gap-1.5 items-center">
      <Loader2 size={12} className="animate-spin" style={{ color: `hsl(${accentHsl})` }} />
      <span className="text-xs text-muted-foreground animate-fade-in">{steps[stepIndex]}</span>
    </div>
  );
};

/* ═════════════════════════════════════════════
   MARKDOWN OUTPUT RENDERER
   ═════════════════════════════════════════════ */
const MarkdownOutput: React.FC<{ content: string; isMindmap?: boolean }> = ({ content, isMindmap }) => {
  if (isMindmap) {
    return (
      <pre className="text-sm text-foreground/85 leading-[2] whitespace-pre-wrap font-mono">
        {content}
      </pre>
    );
  }
  return (
    <div className="prose-output">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
    </div>
  );
};

/* ═════════════════════════════════════════════
   CROSS-FADE VIDEO BACKGROUND
   ═════════════════════════════════════════════ */
const CrossFadeBackground: React.FC<{ atmosphere: Atmosphere }> = ({ atmosphere }) => {
  const videoARef = useRef<HTMLVideoElement>(null);
  const videoBRef = useRef<HTMLVideoElement>(null);
  const [activeSlot, setActiveSlot] = useState<'A' | 'B'>('A');
  const currentVideoUrl = useRef(atmosphere.video);

  useEffect(() => {
    if (atmosphere.video === currentVideoUrl.current) return;
    currentVideoUrl.current = atmosphere.video;
    const incoming = activeSlot === 'A' ? videoBRef.current : videoARef.current;
    if (incoming) {
      incoming.src = atmosphere.video;
      incoming.load();
      incoming.play().catch(() => {});
    }
    setActiveSlot(prev => (prev === 'A' ? 'B' : 'A'));
  }, [atmosphere.video]);

  return (
    <div className="fixed inset-0 z-0 pointer-events-none" data-atmosphere={atmosphere.id}>
      <video ref={videoARef} autoPlay loop muted playsInline
        className={`video-layer ${activeSlot === 'A' ? 'video-layer--active' : 'video-layer--hidden'}`}
        src={ATMOSPHERES[0].video} />
      <video ref={videoBRef} autoPlay loop muted playsInline
        className={`video-layer ${activeSlot === 'B' ? 'video-layer--active' : 'video-layer--hidden'}`} />
      <div className="absolute inset-0 bg-gradient-to-t from-background via-transparent to-background/50 z-[1]" />
      <div className="absolute inset-0 bg-gradient-to-r from-background/30 via-transparent to-background/30 z-[1]" />
    </div>
  );
};

/* ═════════════════════════════════════════════
   ATMOSPHERE SELECTOR
   ═════════════════════════════════════════════ */
const AtmosphereSelector: React.FC<{
  current: Atmosphere;
  onChange: (a: Atmosphere) => void;
}> = ({ current, onChange }) => (
  <div className="fixed bottom-8 left-1/2 -translate-x-1/2 z-50 animate-slide-up">
    <div className="atmo-selector rounded-full flex items-center gap-1 px-2 py-2">
      {ATMOSPHERES.map(a => (
        <button key={a.id} onClick={() => onChange(a)}
          className={`atmo-option ${current.id === a.id ? 'atmo-option--active' : ''}`}
          title={a.label}>
          {a.icon}
          <span className={`text-xs font-medium whitespace-nowrap transition-all ${
            current.id === a.id ? 'text-white max-w-[80px] opacity-100' : 'max-w-0 opacity-0 overflow-hidden'
          }`} style={{ transition: 'max-width 0.3s, opacity 0.3s' }}>
            {a.label}
          </span>
        </button>
      ))}
    </div>
  </div>
);

/* ═════════════════════════════════════════════
   NAVIGATION
   ═════════════════════════════════════════════ */
const Navbar: React.FC<{ onSettingsClick: () => void; hasApiKey: boolean }> = ({ onSettingsClick, hasApiKey }) => (
  <nav className="relative z-20 max-w-7xl mx-auto px-8 py-6 flex flex-row justify-between items-center">
    <div className="text-3xl tracking-tight text-foreground cursor-pointer"
      style={{ fontFamily: "'Instrument Serif', serif" }}>
      Velorah<sup className="text-xs">®</sup>
    </div>
    <div className="hidden md:flex items-center space-x-8">
      <a href="#hero" className="text-sm text-foreground transition-colors">Study Room</a>
      <a href="#intelligence" className="text-sm text-muted-foreground hover:text-foreground transition-colors">Intelligence</a>
      <a href="#heatmap" className="text-sm text-muted-foreground hover:text-foreground transition-colors">Progress</a>
    </div>
    <div className="flex items-center gap-3">
      <button onClick={onSettingsClick}
        className="relative liquid-glass rounded-full p-2.5 text-foreground hover:scale-[1.05] transition-transform"
        title="API Settings">
        <Settings size={16} />
        {!hasApiKey && (
          <span className="absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-amber-400 animate-pulse" />
        )}
      </button>
    </div>
  </nav>
);

/* ═════════════════════════════════════════════
   API KEY SETTINGS MODAL
   ═════════════════════════════════════════════ */
const SettingsModal: React.FC<{
  isOpen: boolean;
  onClose: () => void;
  apiKeys: ApiKeys;
  onApiKeysChange: (keys: ApiKeys) => void;
  accentHsl: string;
}> = ({ isOpen, onClose, apiKeys, onApiKeysChange, accentHsl }) => {
  const [localKeys, setLocalKeys] = useState(apiKeys);

  useEffect(() => { setLocalKeys(apiKeys); }, [apiKeys, isOpen]);

  if (!isOpen) return null;

  const handleSave = () => {
    onApiKeysChange(localKeys);
    onClose();
  };

  return (
    <div className="fixed inset-0 z-[100] modal-overlay flex items-center justify-center p-6 animate-fade-in"
      onClick={onClose}>
      <div className="liquid-glass-deep rounded-3xl p-8 max-w-lg w-full animate-slide-up"
        onClick={e => e.stopPropagation()}>
        <div className="flex items-center justify-between mb-6">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full flex items-center justify-center"
              style={{ background: `hsla(${accentHsl} / 0.15)` }}>
              <Key size={18} style={{ color: `hsl(${accentHsl})` }} />
            </div>
            <div>
              <h3 className="text-lg tracking-tight" style={{ fontFamily: "'Instrument Serif', serif" }}>
                AI Configuration
              </h3>
              <p className="text-xs text-muted-foreground mt-0.5">
                Connect your keys to unlock the intelligence engine
              </p>
            </div>
          </div>
          <button onClick={onClose} className="text-muted-foreground hover:text-foreground p-2 rounded-full hover:bg-white/5">
            <X size={16} />
          </button>
        </div>

        <div className="space-y-6 max-h-[60vh] overflow-y-auto pr-2 custom-scrollbar">
          <div>
            <label className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground mb-2 block">
              Gemini API Key
            </label>
            <input
              type="password"
              className="chat-input w-full px-5 py-3.5 text-sm"
              placeholder="AIzaSy..."
              value={localKeys.gemini}
              onChange={e => setLocalKeys(prev => ({ ...prev, gemini: e.target.value }))}
            />
          </div>

          <div>
            <label className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground mb-2 block">
              OpenAI (ChatGPT) API Key
            </label>
            <input
              type="password"
              className="chat-input w-full px-5 py-3.5 text-sm"
              placeholder="sk-proj-..."
              value={localKeys.openai}
              onChange={e => setLocalKeys(prev => ({ ...prev, openai: e.target.value }))}
            />
          </div>

          <div>
            <label className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground mb-2 block">
              OpenRouter API Key (Free Models)
            </label>
            <input
              type="password"
              className="chat-input w-full px-5 py-3.5 text-sm"
              placeholder="sk-or-v1-..."
              value={localKeys.openrouter}
              onChange={e => setLocalKeys(prev => ({ ...prev, openrouter: e.target.value }))}
            />
            <p className="text-[10px] text-muted-foreground mt-2">
              For Gemma, GPT-OSS and more via <a href="https://openrouter.ai" target="_blank" rel="noreferrer" className="underline hover:text-foreground transition-colors">OpenRouter</a>
            </p>
          </div>

          <div>
            <label className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground mb-2 block">
              NVIDIA NIM API Key
            </label>
            <input
              type="password"
              className="chat-input w-full px-5 py-3.5 text-sm"
              placeholder="nvapi-..."
              value={localKeys.nvidia}
              onChange={e => setLocalKeys(prev => ({ ...prev, nvidia: e.target.value }))}
            />
            <p className="text-[10px] text-muted-foreground mt-2">
              For high-performance models via <a href="https://build.nvidia.com" target="_blank" rel="noreferrer" className="underline hover:text-foreground transition-colors">NVIDIA Build</a>
            </p>
          </div>

          <div>
            <label className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground mb-2 block">
              Local LLM Server (Ollama / LM Studio)
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                className="chat-input w-2/3 px-5 py-3.5 text-sm"
                placeholder="http://127.0.0.1:11434"
                value={localKeys.localUrl || ''}
                onChange={e => setLocalKeys(prev => ({ ...prev, localUrl: e.target.value }))}
              />
              <input
                type="text"
                className="chat-input w-1/3 px-5 py-3.5 text-sm"
                placeholder="llama3"
                value={localKeys.localModel || ''}
                onChange={e => setLocalKeys(prev => ({ ...prev, localModel: e.target.value }))}
              />
            </div>
            <p className="text-[10px] text-muted-foreground mt-2">
              Enter base URL and model name (e.g. <code>http://127.0.0.1:11434</code> and <code>gemma:7b</code>). Requires CORS to be enabled.
            </p>
          </div>
        </div>

        <div className="flex gap-3 justify-end mt-8">
          <button onClick={onClose}
            className="rounded-full px-6 py-2.5 text-sm text-muted-foreground hover:text-foreground transition-colors">
            Cancel
          </button>
          <button onClick={handleSave}
            className="rounded-full px-8 py-2.5 text-sm font-medium transition-all hover:scale-[1.03]"
            style={{ background: `hsl(${accentHsl})`, color: 'hsl(0 0% 4%)' }}>
            Save Keys
          </button>
        </div>
      </div>
    </div>
  );
};

/* ═════════════════════════════════════════════
   POMODORO FOCUS TIMER
   ═════════════════════════════════════════════ */
const FocusTimer: React.FC<{
  accentHsl: string;
  onSessionComplete: () => void;
}> = ({ accentHsl, onSessionComplete }) => {
  const [duration, setDuration] = useState(25);
  const [timeLeft, setTimeLeft] = useState(25 * 60);
  const [isActive, setIsActive] = useState(false);
  const hasCompletedRef = useRef(false);

  useEffect(() => {
    let interval: number | undefined;
    if (isActive && timeLeft > 0) {
      interval = setInterval(() => setTimeLeft(prev => prev - 1), 1000);
    } else if (timeLeft === 0 && isActive) {
      setIsActive(false);
      if (!hasCompletedRef.current) {
        hasCompletedRef.current = true;
        onSessionComplete();
      }
    }
    return () => clearInterval(interval);
  }, [isActive, timeLeft, onSessionComplete]);

  const toggleTimer = () => { hasCompletedRef.current = false; setIsActive(!isActive); };
  const resetTimer = () => { setIsActive(false); setTimeLeft(duration * 60); hasCompletedRef.current = false; };
  const setPreset = (m: number) => { setDuration(m); setTimeLeft(m * 60); setIsActive(false); hasCompletedRef.current = false; };
  const formatTime = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, '0')}`;

  const progress = 1 - timeLeft / (duration * 60);
  const circumference = 2 * Math.PI * 88;

  return (
    <div className="liquid-glass rounded-3xl p-8 w-full max-w-sm animate-fade-rise-delay-2 border border-white/5">
      <div className="flex flex-col items-center">
        <h3 className="text-[10px] uppercase tracking-[0.2em] text-muted-foreground mb-6">Focus Session</h3>
        <div className="relative w-48 h-48 flex items-center justify-center">
          <svg className="absolute inset-0 -rotate-90" viewBox="0 0 192 192">
            <circle cx="96" cy="96" r="88" fill="none" stroke="rgba(255,255,255,0.04)" strokeWidth="2" />
            <circle cx="96" cy="96" r="88" fill="none" stroke={`hsl(${accentHsl})`} strokeWidth="2"
              strokeDasharray={circumference} strokeDashoffset={circumference * (1 - progress)}
              strokeLinecap="round" className="transition-all duration-1000 ease-linear" />
          </svg>
          <span className="text-5xl font-light tracking-tight tabular-nums" style={{ fontFamily: "'Inter', sans-serif" }}>
            {formatTime(timeLeft)}
          </span>
        </div>
        <div className="flex gap-2 mt-6 mb-6">
          {[15, 25, 45, 60].map(m => (
            <button key={m} onClick={() => setPreset(m)}
              className={`text-xs px-3 py-1.5 rounded-full transition-all ${
                duration === m ? 'bg-white/10 text-white' : 'text-muted-foreground hover:text-white hover:bg-white/5'
              }`}>{m}m</button>
          ))}
        </div>
        <div className="flex gap-3">
          <button onClick={toggleTimer} className="rounded-full p-4 transition-transform hover:scale-110"
            style={{ background: `hsl(${accentHsl})`, color: 'hsl(0 0% 4%)' }}>
            {isActive ? <Pause size={22} /> : <Play size={22} />}
          </button>
          <button onClick={resetTimer} className="liquid-glass border border-white/10 rounded-full p-4 hover:scale-110 transition-transform">
            <RotateCcw size={22} />
          </button>
        </div>
      </div>
    </div>
  );
};

/* ═════════════════════════════════════════════
   HERO
   ═════════════════════════════════════════════ */
const Hero: React.FC<{ accentHsl: string; onSessionComplete: () => void }> = ({ accentHsl, onSessionComplete }) => (
  <section id="hero" className="relative z-10 flex flex-col lg:flex-row items-center justify-between max-w-7xl mx-auto px-10 pt-16 pb-32 gap-16 min-h-[85vh]">
    <div className="flex-1 text-left">
      <h1 className="text-5xl sm:text-7xl md:text-[5.5rem] leading-[0.92] tracking-[-2.46px] font-normal animate-fade-rise"
        style={{ fontFamily: "'Instrument Serif', serif" }}>
        Focus is its own{' '}
        <em className="not-italic" style={{ color: `hsl(${accentHsl})` }}>sanctuary.</em>
      </h1>
      <p className="text-muted-foreground text-base sm:text-lg max-w-xl mt-8 leading-relaxed animate-fade-rise-delay">
        Built for students who crave depth in their work. Velorah merges high-performance focus tools with immersive environments, helping you master concepts in total silence.
      </p>
      <div className="mt-12 flex flex-wrap gap-4 animate-fade-rise-delay-2">
        <a href="#intelligence" className="liquid-glass rounded-full px-10 py-4 text-base text-foreground hover:scale-[1.03] transition-transform cursor-pointer inline-flex items-center gap-2">
          <Layers size={18} /> Notes Intelligence
        </a>
        <a href="#heatmap" className="px-8 py-4 text-sm text-muted-foreground hover:text-foreground transition-colors underline underline-offset-8 cursor-pointer">
          View Progress
        </a>
      </div>
    </div>
    <FocusTimer accentHsl={accentHsl} onSessionComplete={onSessionComplete} />
  </section>
);


/* ═════════════════════════════════════════════
   NOTES INTELLIGENCE SECTION
   ═════════════════════════════════════════════ */
const NotesIntelligence: React.FC<{ accentHsl: string; apiKeys: ApiKeys; onNeedKey: () => void }> = ({ accentHsl, apiKeys, onNeedKey }) => {
  const [notes, setNotes] = useState('');
  const [fileName, setFileName] = useState('');
  const [activeMode, setActiveMode] = useState<string>('essence');
  const [output, setOutput] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isParsing, setIsParsing] = useState(false);
  const [error, setError] = useState('');
  const [selectedModel, setSelectedModel] = useState<string>(() => {
    if (apiKeys.localUrl) return `local:${apiKeys.localModel || 'llama3'}`;
    if (apiKeys.nvidia) return 'nvidia/google/gemma-4-31b-it';
    if (apiKeys.openrouter) return 'google/gemma-2-9b-it:free';
    if (apiKeys.openai) return 'gpt-4o-mini';
    return 'gemini-2.0-flash';
  });
  // Oracle Chat State
  const [chatMessages, setChatMessages] = useState<{ role: 'user' | 'ai'; text: string }[]>([]);
  const [chatInput, setChatInput] = useState('');
  const [isChatThinking, setIsChatThinking] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);
  const outputRef = useRef<HTMLDivElement>(null);
  const [localModels, setLocalModels] = useState<string[]>([]);

  // Auto-detect locally installed Ollama models
  useEffect(() => {
    if (!apiKeys.localUrl) { setLocalModels([]); return; }
    const baseUrl = apiKeys.localUrl.replace(/\/$/, '') || 'http://127.0.0.1:11434';
    const isOllama = baseUrl.includes('127.0.0.1:11434') || baseUrl.includes('localhost:11434');
    const fetchUrl = isOllama ? '/ollama-api/api/tags' : `${baseUrl}/api/tags`;
    fetch(fetchUrl)
      .then(r => r.json())
      .then(data => {
        if (data.models && Array.isArray(data.models)) {
          setLocalModels(data.models.map((m: any) => m.name));
        }
      })
      .catch(() => {
        // If auto-detect fails, fallback to manual model name
        if (apiKeys.localModel) setLocalModels([apiKeys.localModel]);
      });
  }, [apiKeys.localUrl, apiKeys.localModel]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [chatMessages]);

  useEffect(() => {
    const currentProvider = getProvider(selectedModel);
    const hasKey = currentProvider === 'local' ? !!apiKeys.localUrl : !!apiKeys[currentProvider];
    if (!hasKey) {
      if (apiKeys.localUrl) setSelectedModel(`local:${apiKeys.localModel || 'llama3'}`);
      else if (apiKeys.nvidia) setSelectedModel('nvidia/google/gemma-4-31b-it');
      else if (apiKeys.openai) setSelectedModel('gpt-4o-mini');
      else if (apiKeys.openrouter) setSelectedModel('google/gemma-2-9b-it:free');
      else if (apiKeys.gemini) setSelectedModel('gemini-2.0-flash');
    }
  }, [apiKeys, selectedModel]);

  const getProvider = (model: string): 'gemini' | 'openai' | 'openrouter' | 'nvidia' | 'local' => {
    if (model.startsWith('local:')) return 'local';
    if (model.startsWith('nvidia/')) return 'nvidia';
    if (model.includes('/') || model.includes(':free')) return 'openrouter';
    if (model.includes('gpt')) return 'openai';
    return 'gemini';
  };

  const provider = getProvider(selectedModel);
  const effectiveKey = provider === 'local' 
    ? JSON.stringify({ url: apiKeys.localUrl || 'http://127.0.0.1:11434', model: selectedModel.replace('local:', '') })
    : apiKeys[provider];

  // File handling
  const handleFile = async (file: File) => {
    setFileName(file.name);
    const isPDF = file.name.toLowerCase().endsWith('.pdf') || file.type === 'application/pdf';

    if (isPDF) {
      setIsParsing(true);
      try {
        const text = await extractTextFromPDF(file);
        setNotes(text);
      } catch (err) {
        console.error('PDF parse error:', err);
        setNotes('⚠ Could not extract text from this PDF. Try pasting the content manually.');
      } finally {
        setIsParsing(false);
      }
    } else {
      const reader = new FileReader();
      reader.onload = (e) => setNotes(e.target?.result as string);
      reader.readAsText(file);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
  };

  const handleProcess = async () => {
    if (!notes.trim() || activeMode === 'oracle') return;
    if (!effectiveKey) { onNeedKey(); return; }

    setIsProcessing(true);
    setOutput('');
    setError('');

    try {
      const prompt = MODE_PROMPTS[activeMode] || MODE_PROMPTS.essence;
      const result = await callAI(
        effectiveKey,
        provider,
        prompt,
        notes,
        [],
        selectedModel,
        (fullText) => {
          setOutput(fullText);
        }
      );
      setOutput(result);
    } catch (err: any) {
      setError(err.message || 'An error occurred. Check your API key.');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleAskOracle = async () => {
    if (!chatInput.trim() || !notes.trim()) return;
    if (!effectiveKey) { onNeedKey(); return; }

    const question = chatInput;
    setChatMessages(prev => [...prev, { role: 'user', text: question }]);
    setChatInput('');
    setIsChatThinking(true);

    try {
      const history = chatMessages.map(m => ({
        role: m.role === 'user' ? 'user' : 'ai',
        text: m.text,
      }));

      const systemContext = `You are The Oracle — an expert tutor embedded in a study environment. The student has provided you with their study notes below. Answer their questions thoroughly, accurately, and ONLY based on the provided notes. Format your answers with markdown.\n\n--- STUDENT'S NOTES ---\n${notes}\n--- END NOTES ---`;

      setChatMessages(prev => [...prev, { role: 'ai', text: '' }]);

      const result = await callAI(
        effectiveKey, 
        provider, 
        systemContext, 
        question, 
        history, 
        selectedModel,
        (fullText) => {
          setChatMessages(prev => {
            const next = [...prev];
            next[next.length - 1] = { role: 'ai', text: fullText };
            return next;
          });
        }
      );
      
      setChatMessages(prev => {
        const next = [...prev];
        next[next.length - 1] = { role: 'ai', text: result };
        return next;
      });
    } catch (err: any) {
      setChatMessages(prev => [...prev, { role: 'ai', text: `⚠ Error: ${err.message}` }]);
    } finally {
      setIsChatThinking(false);
    }
  };

  const isOracle = activeMode === 'oracle';

  return (
    <section id="intelligence" className="relative z-10 max-w-6xl mx-auto px-10 pb-32">
      <div className="section-divider mb-20" />

      {/* Header */}
      <div className="flex items-center gap-3 mb-2">
        <Brain size={22} style={{ color: `hsl(${accentHsl})` }} />
        <h2 className="text-3xl tracking-tight" style={{ fontFamily: "'Instrument Serif', serif" }}>
          Notes Intelligence
        </h2>
      </div>
      
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 mb-10">
        <p className="text-sm text-muted-foreground max-w-xl">
          Feed your notes into Velorah's intelligence engine. Choose a lens to see your material in a new light — or summon The Oracle to answer anything.
        </p>
        
        <div className="flex items-center gap-4">
          {/* Model Selector */}
          <div className="relative group">
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="appearance-none bg-white/5 border border-white/10 rounded-full px-5 py-2 text-[10px] uppercase tracking-wider font-semibold focus:outline-none focus:ring-1 focus:ring-white/20 transition-all cursor-pointer hover:bg-white/10"
              style={{ color: `hsl(${accentHsl})` }}
            >
              {apiKeys.gemini ? <option value="gemini-2.0-flash">Gemini 2.0 Flash</option> : null}
              {apiKeys.openai ? <option value="gpt-4o-mini">GPT-4o Mini</option> : null}
              {apiKeys.openrouter ? (
                <>
                  <option value="google/gemma-2-9b-it:free">Gemma 2 9b (Free)</option>
                  <option value="google/gemma-7b-it:free">Gemma 7b (Free)</option>
                  <option value="openai/gpt-oss-120b:free">GPT-OSS 120b (Free)</option>
                  <option value="google/gemma-2-27b-it:free">Gemma 2 27b (Free)</option>
                  <option value="google/gemma-4-31b-it:free">Gemma 4 31b (Free)</option>
                </>
              ) : null}
              {apiKeys.nvidia ? (
                <>
                  <option value="nvidia/google/gemma-4-31b-it">Gemma 4 31b (NVIDIA)</option>
                  <option value="nvidia/google/gemma-2-27b-it">Gemma 2 27b (NVIDIA)</option>
                  <option value="nvidia/google/gemma-2-9b-it">Gemma 2 9b (NVIDIA)</option>
                </>
              ) : null}
              {localModels.length > 0 ? (
                <>
                  {localModels.map(m => (
                    <option key={m} value={`local:${m}`}>
                      ⚡ {m.replace(':latest', '')} (Local)
                    </option>
                  ))}
                </>
              ) : apiKeys.localUrl ? (
                <option value={`local:${apiKeys.localModel || 'llama3'}`}>
                  ⚡ {apiKeys.localModel || 'llama3'} (Local)
                </option>
              ) : null}
            </select>
            <div className="absolute right-4 top-1/2 -translate-y-1/2 pointer-events-none opacity-50">
              <ChevronDown size={10} />
            </div>
          </div>
        </div>
      </div>

      {/* API Key Warning */}
      {!effectiveKey && (
        <button onClick={onNeedKey}
          className="flex items-center gap-2 text-xs text-amber-400/80 mb-6 hover:text-amber-300 transition-colors">
          <Key size={12} /> Add the {provider} API key in Settings to use {selectedModel}
        </button>
      )}

      {/* Mode Selector */}
      <div className="flex flex-wrap gap-2 mb-8">
        {INTELLIGENCE_MODES.map(mode => (
          <button key={mode.id} onClick={() => { setActiveMode(mode.id); setOutput(''); setError(''); }}
            className={`mode-pill flex items-center gap-2 ${activeMode === mode.id ? 'mode-pill--active text-foreground' : 'text-muted-foreground'}`}>
            <span style={activeMode === mode.id ? { color: `hsl(${accentHsl})` } : {}}>{mode.icon}</span>
            <span>{mode.label}</span>
          </button>
        ))}
      </div>

      {/* Active Mode Description */}
      <p className="text-xs text-muted-foreground mb-6 italic">
        {INTELLIGENCE_MODES.find(m => m.id === activeMode)?.description}
      </p>

      {/* Input + Output Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Left: Input Area */}
        <div className="flex flex-col gap-4">
          {/* File Drop Zone */}
          <div className={`drop-zone p-6 flex flex-col items-center justify-center gap-3 ${isDragging ? 'drop-zone--active' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => document.getElementById('file-upload')?.click()}>
            <input id="file-upload" type="file" accept=".txt,.md,.pdf,.doc" className="hidden" onChange={handleFileSelect} />
            {isParsing ? (
              <div className="flex items-center gap-3">
                <Loader2 size={18} className="animate-spin" style={{ color: `hsl(${accentHsl})` }} />
                <span className="text-sm text-foreground">Extracting text from PDF...</span>
              </div>
            ) : fileName ? (
              <div className="flex items-center gap-3">
                <FileText size={18} style={{ color: `hsl(${accentHsl})` }} />
                <span className="text-sm text-foreground">{fileName}</span>
                <button onClick={(e) => { e.stopPropagation(); setFileName(''); setNotes(''); }}
                  className="text-muted-foreground hover:text-foreground"><X size={14} /></button>
              </div>
            ) : (
              <>
                <Upload size={22} className="text-muted-foreground" />
                <span className="text-xs text-muted-foreground text-center">
                  Drop a file here or <span className="underline">browse</span>
                  <br /><span className="text-[10px]">.txt, .md, .pdf supported</span>
                </span>
              </>
            )}
          </div>

          {/* Text Area */}
          <textarea className="notes-textarea w-full h-56 p-6 text-sm leading-relaxed"
            placeholder="Or paste your notes directly here...&#10;&#10;Lectures, textbook passages, research papers — anything you need to understand deeply."
            value={notes}
            onChange={(e) => setNotes(e.target.value)} />

          {/* Character count */}
          {notes.trim() && (
            <p className="text-[10px] text-muted-foreground">
              {notes.length.toLocaleString()} characters · ~{Math.ceil(notes.split(/\s+/).length)} words
            </p>
          )}

          {/* Process Button (hidden for Oracle mode) */}
          {!isOracle && (
            <button onClick={handleProcess}
              className="rounded-full px-8 py-3.5 text-sm font-medium transition-all hover:scale-[1.03] flex items-center justify-center gap-2 self-start"
              style={{
                background: `hsl(${accentHsl})`,
                color: 'hsl(0 0% 4%)',
                opacity: notes.trim() ? 1 : 0.35,
              }}
              disabled={!notes.trim() || isProcessing}>
              {isProcessing ? (
                <><Loader2 size={15} className="animate-spin" /> Processing...</>
              ) : (
                <><Zap size={15} /> Illuminate</>
              )}
            </button>
          )}
        </div>

        {/* Right: Output Area */}
        <div className="liquid-glass-subtle rounded-2xl min-h-[340px] flex flex-col">
          {/* Output Header */}
          <div className="px-6 pt-5 pb-3 border-b border-white/5 flex items-center gap-2">
            <div className="w-2 h-2 rounded-full" style={{ background: `hsl(${accentHsl})` }} />
            <span className="text-[10px] uppercase tracking-[0.15em] text-muted-foreground">
              {INTELLIGENCE_MODES.find(m => m.id === activeMode)?.label}
            </span>
          </div>

          {/* Output Body */}
          {isOracle ? (
            /* Oracle Chat Mode */
            <div className="flex flex-col flex-1">
              <div className="flex-1 p-6 overflow-y-auto max-h-[400px] space-y-4">
                {chatMessages.length === 0 && (
                  <div className="flex flex-col items-center justify-center h-full gap-3 text-center min-h-[200px]">
                    <MessageCircle size={28} className="text-white/8" />
                    <p className="text-xs text-white/15 max-w-xs">
                      {notes.trim()
                        ? 'Ask The Oracle anything about your notes...'
                        : 'Add notes first, then ask The Oracle any question about them.'}
                    </p>
                  </div>
                )}
                {chatMessages.map((msg, i) => (
                  <React.Fragment key={i}>
                    {(msg.text || msg.role === 'user') && (
                      <div className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'} animate-slide-up`}>
                        <div className={`max-w-[90%] rounded-2xl px-5 py-3.5 text-sm leading-relaxed ${
                          msg.role === 'user'
                            ? 'bg-white/8 text-foreground rounded-br-sm'
                            : 'text-foreground/90 rounded-bl-sm'
                        }`} style={msg.role === 'ai' ? { background: `hsla(${accentHsl} / 0.06)` } : {}}>
                          {msg.role === 'ai' ? (
                            <MarkdownOutput content={msg.text} />
                          ) : (
                            <p>{msg.text}</p>
                          )}
                        </div>
                      </div>
                    )}
                  </React.Fragment>
                ))}
                {isChatThinking && chatMessages[chatMessages.length - 1]?.role === 'ai' && !chatMessages[chatMessages.length - 1]?.text && (
                  <div className="flex justify-start animate-fade-in">
                    <div className="rounded-2xl px-4 py-3 rounded-bl-sm" style={{ background: `hsla(${accentHsl} / 0.06)` }}>
                        <OracleThinkingLoader accentHsl={accentHsl} wordCount={Math.ceil(notes.split(/\s+/).length)} />
                    </div>
                  </div>
                )}
                <div ref={chatEndRef} />
              </div>
              <div className="p-4 border-t border-white/5">
                <div className="flex gap-2">
                  <input className="chat-input flex-1 px-5 py-3 text-sm"
                    placeholder={notes.trim() ? "Ask a question about your notes..." : "Add notes first..."}
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && handleAskOracle()}
                    disabled={!notes.trim() || isChatThinking} />
                  <button onClick={handleAskOracle}
                    className="rounded-full p-3 transition-transform hover:scale-110"
                    style={{ background: `hsl(${accentHsl})`, color: 'hsl(0 0% 4%)', opacity: chatInput.trim() && notes.trim() ? 1 : 0.35 }}
                    disabled={!chatInput.trim() || !notes.trim() || isChatThinking}>
                    <Send size={16} />
                  </button>
                </div>
              </div>
            </div>
          ) : (
            /* Standard Output */
            <div ref={outputRef} className="p-6 flex-1 overflow-y-auto max-h-[500px]">
              {isProcessing && !output && (
                <div className="flex flex-col items-center justify-center min-h-[200px] gap-4">
                  <OracleThinkingLoader accentHsl={accentHsl} wordCount={Math.ceil(notes.split(/\s+/).length)} />
                </div>
              )}
              {error && (
                <div className="text-sm text-red-400/80 leading-relaxed p-4 rounded-xl bg-red-400/5">
                  ⚠ {error}
                </div>
              )}
              {/* Show output as it streams, even while processing */}
              {!error && output && (
                <div className="animate-fade-in">
                  <MarkdownOutput content={output} isMindmap={activeMode === 'neuralweb'} />
                  {isProcessing && (
                    <div className="flex items-center gap-2 mt-4 opacity-50">
                      <Loader2 size={12} className="animate-spin" style={{ color: `hsl(${accentHsl})` }} />
                      <span className="text-[10px]">Streaming deep analysis...</span>
                    </div>
                  )}
                </div>
              )}
              {!isProcessing && !error && !output && (
                <div className="flex flex-col items-center justify-center h-full gap-3 min-h-[200px]">
                  <Layers size={28} className="text-white/8" />
                  <p className="text-xs text-white/15 text-center max-w-xs">
                    Your illuminated notes will appear here
                  </p>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
};

/* ═════════════════════════════════════════════
   SESSION MEMORY MODAL
   ═════════════════════════════════════════════ */
interface MemoryEntry {
  id: number;
  text: string;
  timestamp: Date;
  atmosphere: string;
  duration: number;
}

const SessionMemoryModal: React.FC<{
  isOpen: boolean;
  onClose: () => void;
  onSave: (text: string, duration: number) => void;
  accentHsl: string;
}> = ({ isOpen, onClose, onSave, accentHsl }) => {
  const [recallText, setRecallText] = useState('');
  const [recallTime, setRecallTime] = useState(120);
  const [isCountingDown, setIsCountingDown] = useState(false);

  useEffect(() => {
    if (isOpen) { setRecallText(''); setRecallTime(120); setIsCountingDown(true); }
    else setIsCountingDown(false);
  }, [isOpen]);

  useEffect(() => {
    let interval: number | undefined;
    if (isCountingDown && recallTime > 0) interval = setInterval(() => setRecallTime(prev => prev - 1), 1000);
    else if (recallTime === 0) setIsCountingDown(false);
    return () => clearInterval(interval);
  }, [isCountingDown, recallTime]);

  if (!isOpen) return null;

  const handleSave = () => { if (recallText.trim()) onSave(recallText, 120 - recallTime); onClose(); };
  const formatTime = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toString().padStart(2, '0')}`;

  return (
    <div className="fixed inset-0 z-[100] modal-overlay flex items-center justify-center p-6 animate-fade-in">
      <div className="liquid-glass-deep rounded-3xl p-10 max-w-2xl w-full animate-slide-up">
        <div className="flex items-center justify-between mb-8">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full flex items-center justify-center animate-breathe"
              style={{ background: `hsla(${accentHsl} / 0.15)` }}>
              <Brain size={20} style={{ color: `hsl(${accentHsl})` }} />
            </div>
            <div>
              <h3 className="text-xl tracking-tight" style={{ fontFamily: "'Instrument Serif', serif" }}>Session Complete</h3>
              <p className="text-xs text-muted-foreground mt-0.5">What do you remember? Write everything — don't think, just recall.</p>
            </div>
          </div>
          <button onClick={onClose} className="text-muted-foreground hover:text-foreground transition-colors p-2 rounded-full hover:bg-white/5">
            <X size={18} />
          </button>
        </div>

        <div className="flex items-center gap-3 mb-6">
          <Clock size={14} className="text-muted-foreground" />
          <div className="flex-1 h-1 rounded-full bg-white/5 overflow-hidden">
            <div className="h-full rounded-full transition-all duration-1000 ease-linear"
              style={{ width: `${(recallTime / 120) * 100}%`, background: recallTime > 30 ? `hsl(${accentHsl})` : 'hsl(0 70% 55%)' }} />
          </div>
          <span className={`text-xs tabular-nums font-medium ${recallTime <= 30 ? 'text-red-400' : 'text-muted-foreground'}`}>
            {formatTime(recallTime)}
          </span>
        </div>

        <textarea className="notes-textarea w-full h-48 p-6 text-sm leading-relaxed mb-6"
          placeholder="Start typing everything you remember from your study session..."
          value={recallText} onChange={(e) => setRecallText(e.target.value)} autoFocus />

        <div className="flex items-center justify-between">
          <p className="text-[10px] text-muted-foreground max-w-xs">
            Active recall strengthens neural pathways. The harder the retrieval, the stronger the memory.
          </p>
          <button onClick={handleSave}
            className="rounded-full px-8 py-3 text-sm font-medium transition-all hover:scale-[1.03] flex items-center gap-2"
            style={{ background: `hsl(${accentHsl})`, color: 'hsl(0 0% 4%)' }}>
            Save Memory <ArrowRight size={14} />
          </button>
        </div>
      </div>
    </div>
  );
};

/* ═════════════════════════════════════════════
   MEMORY JOURNAL
   ═════════════════════════════════════════════ */
const MemoryJournal: React.FC<{ entries: MemoryEntry[]; accentHsl: string }> = ({ entries, accentHsl }) => {
  if (entries.length === 0) return null;
  return (
    <section id="memories" className="relative z-10 max-w-5xl mx-auto px-10 pb-32">
      <div className="section-divider mb-20" />
      <div className="flex items-center gap-3 mb-2">
        <Lightbulb size={20} style={{ color: `hsl(${accentHsl})` }} />
        <h2 className="text-3xl tracking-tight" style={{ fontFamily: "'Instrument Serif', serif" }}>Session Memories</h2>
      </div>
      <p className="text-sm text-muted-foreground mb-10">Everything you recalled after each focus session — your raw thinking, preserved.</p>
      <div className="space-y-4">
        {entries.map(entry => {
          const atmo = ATMOSPHERES.find(a => a.id === entry.atmosphere);
          return (
            <div key={entry.id} className="liquid-glass-subtle rounded-2xl p-6 animate-slide-up">
              <div className="flex items-center gap-3 mb-4">
                <div className="w-2 h-2 rounded-full" style={{ background: `hsl(${atmo?.accentHsl || accentHsl})` }} />
                <span className="text-[10px] uppercase tracking-widest text-muted-foreground">
                  {entry.timestamp.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })} · {entry.timestamp.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' })}
                </span>
                <span className="text-[10px] text-muted-foreground">· {entry.duration}s recall · {atmo?.label || 'Sanctuary'}</span>
              </div>
              <p className="text-sm text-foreground/80 leading-relaxed">{entry.text}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
};

/* ═════════════════════════════════════════════
   MASTERY HEATMAP
   ═════════════════════════════════════════════ */
const getHeatmapColor = (intensity: number, atmosphereId: string): string => {
  if (intensity === 0) return 'rgba(255,255,255,0.03)';
  const atmo = ATMOSPHERES.find(a => a.id === atmosphereId);
  const hsl = atmo?.accentHsl || '201 100% 40%';
  const opacityMap: Record<number, number> = { 1: 0.25, 2: 0.45, 3: 0.65, 4: 0.85 };
  return `hsla(${hsl} / ${opacityMap[Math.min(intensity, 4)] || 0.85})`;
};

const MasteryHeatmap: React.FC<{ entries: MemoryEntry[] }> = ({ entries }) => {
  const heatmapData = useMemo<{ date: string; hours: number; atmosphere: string }[][]>(() => {
    const weeks = 16;
    const data: { date: string; hours: number; atmosphere: string }[][] = [];
    const now = new Date();
    
    // Group real memory sessions by date
    const groupedByDate: Record<string, { durationSec: number, atmosphere: string }> = {};
    entries.forEach(entry => {
      const dStr = entry.timestamp.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
      if (!groupedByDate[dStr]) {
        groupedByDate[dStr] = { durationSec: 0, atmosphere: entry.atmosphere };
      }
      groupedByDate[dStr].durationSec += (entry.duration || 0);
    });

    for (let w = 0; w < weeks; w++) {
      const week: { date: string; hours: number; atmosphere: string }[] = [];
      for (let d = 0; d < 7; d++) {
        const daysAgo = (weeks - 1 - w) * 7 + (6 - d);
        const date = new Date(now);
        date.setDate(date.getDate() - daysAgo);
        const dStr = date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
        
        let intensity = 0;
        let atmosphere = 'clouds'; // default
        
        if (groupedByDate[dStr]) {
          // 1 block of intensity = ~60 seconds of focused recall
          intensity = Math.min(Math.ceil(groupedByDate[dStr].durationSec / 60), 4);
          atmosphere = groupedByDate[dStr].atmosphere;
        }
        week.push({ date: dStr, hours: intensity, atmosphere });
      }
      data.push(week);
    }
    return data;
  }, [entries]);

  const [hoveredCell, setHoveredCell] = useState<{ date: string; hours: number; atmosphere: string } | null>(null);
  const days = ['Mon', '', 'Wed', '', 'Fri', '', ''];
  const totalHours = Math.round(heatmapData.flat().reduce((sum: number, d) => sum + d.hours, 0) / 4); // rough approximation
  const allDays = heatmapData.flat();
  let streak = 0;
  for (let i = allDays.length - 1; i >= 0; i--) { if (allDays[i].hours > 0) streak++; else break; }

  return (
    <section id="heatmap" className="relative z-10 max-w-5xl mx-auto px-10 pb-32">
      <div className="section-divider mb-20" />
      <div className="liquid-glass-subtle rounded-3xl p-8 sm:p-10">
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center mb-8 gap-4">
          <div>
            <div className="flex items-center gap-3 mb-1">
              <Calendar size={18} className="text-muted-foreground" />
              <h2 className="text-2xl tracking-tight" style={{ fontFamily: "'Instrument Serif', serif" }}>Mastery Heatmap</h2>
            </div>
            <p className="text-xs text-muted-foreground mt-1">Your focus intensity over the last 16 weeks</p>
          </div>
          <div className="flex gap-6">
            <div className="text-right">
              <div className="text-2xl font-light">{totalHours}h</div>
              <div className="text-[10px] uppercase tracking-widest text-muted-foreground">Total Focus</div>
            </div>
            <div className="text-right">
              <div className="text-2xl font-light">{streak}d</div>
              <div className="text-[10px] uppercase tracking-widest text-muted-foreground">Streak</div>
            </div>
          </div>
        </div>
        <div className="flex gap-1 overflow-x-auto pb-2">
          <div className="flex flex-col gap-1 mr-2">
            {days.map((day, i) => (
              <div key={i} className="h-[14px] flex items-center"><span className="text-[10px] text-muted-foreground w-6">{day}</span></div>
            ))}
          </div>
          {heatmapData.map((week: { date: string; hours: number; atmosphere: string }[], wi: number) => (
            <div key={wi} className="flex flex-col gap-1">
              {week.map((day: { date: string; hours: number; atmosphere: string }, di: number) => (
                <div key={di} className="heatmap-cell w-[14px] h-[14px] cursor-pointer"
                  style={{ background: getHeatmapColor(day.hours, day.atmosphere) }}
                  onMouseEnter={() => setHoveredCell(day)} onMouseLeave={() => setHoveredCell(null)} />
              ))}
            </div>
          ))}
        </div>
        {hoveredCell && (
          <div className="mt-4 text-xs text-muted-foreground animate-fade-in">
            <span className="text-foreground">{hoveredCell.date}</span> — {hoveredCell.hours > 0 ? (
              <>{hoveredCell.hours}h in <span className="capitalize text-foreground">{ATMOSPHERES.find(a => a.id === hoveredCell.atmosphere)?.label || 'Sanctuary'}</span></>
            ) : 'No sessions'}
          </div>
        )}
        <div className="flex items-center gap-3 mt-6 flex-wrap">
          <span className="text-[10px] text-muted-foreground">Less</span>
          {[0, 1, 2, 3, 4].map(l => <div key={l} className="heatmap-cell w-[12px] h-[12px]" style={{ background: getHeatmapColor(l, 'clouds') }} />)}
          <span className="text-[10px] text-muted-foreground">More</span>
          <div className="flex-1" />
          <div className="flex gap-3 flex-wrap">
            {ATMOSPHERES.map(a => (
              <div key={a.id} className="flex items-center gap-1.5">
                <div className="w-2 h-2 rounded-full" style={{ background: `hsl(${a.accentHsl})` }} />
                <span className="text-[10px] text-muted-foreground">{a.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
};

/* ═════════════════════════════════════════════
   APP ROOT
   ═════════════════════════════════════════════ */
function App() {
  const [atmosphere, setAtmosphere] = useState<Atmosphere>(ATMOSPHERES[0]);
  const [showMemoryModal, setShowMemoryModal] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [memories, setMemories] = useState<MemoryEntry[]>(() => {
    const saved = localStorage.getItem('velorah_memories');
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        // Dates are stringified as ISO strings in JSON, so we must parse them back to Date objects
        return parsed.map((m: any) => ({ ...m, timestamp: new Date(m.timestamp) }));
      } catch (e) { console.error('Failed to parse memories', e); }
    }
    return [];
  });

  useEffect(() => {
    localStorage.setItem('velorah_memories', JSON.stringify(memories));
  }, [memories]);
  
  const [apiKeys, setApiKeys] = useState<ApiKeys>(() => {
    return {
      gemini: localStorage.getItem('velorah_gemini_key') || '',
      openai: localStorage.getItem('velorah_openai_key') || '',
      openrouter: localStorage.getItem('velorah_openrouter_key') || '',
      nvidia: localStorage.getItem('velorah_nvidia_key') || '',
      localUrl: localStorage.getItem('velorah_local_url') || '',
      localModel: localStorage.getItem('velorah_local_model') || '',
    };
  });

  const applyTheme = useCallback((atmo: Atmosphere) => {
    const root = document.documentElement;
    root.style.setProperty('--accent-glow', atmo.accentHsl);
    root.style.setProperty('--muted-foreground', atmo.mutedHsl);
  }, []);

  useEffect(() => { applyTheme(atmosphere); }, [atmosphere, applyTheme]);

  const handleApiKeysChange = useCallback((keys: ApiKeys) => {
    setApiKeys(keys);
    localStorage.setItem('velorah_gemini_key', keys.gemini);
    localStorage.setItem('velorah_openai_key', keys.openai);
    localStorage.setItem('velorah_openrouter_key', keys.openrouter);
    localStorage.setItem('velorah_nvidia_key', keys.nvidia);
    localStorage.setItem('velorah_local_url', keys.localUrl);
    localStorage.setItem('velorah_local_model', keys.localModel);
  }, []);

  const handleSessionComplete = useCallback(() => setShowMemoryModal(true), []);
  const handleSaveMemory = useCallback((text: string, duration: number) => {
    setMemories(prev => [{ id: Date.now(), text, timestamp: new Date(), atmosphere: atmosphere.id, duration }, ...prev]);
  }, [atmosphere.id]);

  const hasAnyKey = !!(apiKeys.gemini || apiKeys.openai || apiKeys.openrouter || apiKeys.nvidia || apiKeys.localUrl);

  return (
    <main className="relative min-h-screen bg-background text-foreground overflow-x-hidden">
      <CrossFadeBackground atmosphere={atmosphere} />
      <Navbar onSettingsClick={() => setShowSettings(true)} hasApiKey={hasAnyKey} />
      <Hero accentHsl={atmosphere.accentHsl} onSessionComplete={handleSessionComplete} />
      <NotesIntelligence accentHsl={atmosphere.accentHsl} apiKeys={apiKeys} onNeedKey={() => setShowSettings(true)} />
      <MasteryHeatmap entries={memories} />
      <MemoryJournal entries={memories} accentHsl={atmosphere.accentHsl} />
      <AtmosphereSelector current={atmosphere} onChange={setAtmosphere} />
      <SessionMemoryModal isOpen={showMemoryModal} onClose={() => setShowMemoryModal(false)} onSave={handleSaveMemory} accentHsl={atmosphere.accentHsl} />
      <SettingsModal isOpen={showSettings} onClose={() => setShowSettings(false)} apiKeys={apiKeys} onApiKeysChange={handleApiKeysChange} accentHsl={atmosphere.accentHsl} />
      <div className="h-24" />
    </main>
  );
}

export default App;

// Live Hebrew -> multi-language speech translation broadcast server.
//
// Flow:
//   Speaker (iPhone/desktop) captures mic -> streams WAV audio chunks over WebSocket
//   -> server transcribes Hebrew (OpenAI STT) -> translates per viewer language
//   -> broadcasts to viewers over WebSocket.
//
// Single OpenAI API key handles both transcription and translation.

import express from 'express';
import http from 'http';
import crypto from 'crypto';
import { WebSocketServer } from 'ws';
import { fileURLToPath } from 'url';
import path from 'path';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const PORT = process.env.PORT || 3000;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY;
const STT_MODEL = process.env.STT_MODEL || 'gpt-4o-transcribe';
const TRANSLATE_MODEL = process.env.TRANSLATE_MODEL || 'gpt-4o-mini';
const SOURCE_LANG = process.env.SOURCE_LANG || 'he'; // language the speaker talks in
const TRANSLATION_ENGINE = (process.env.TRANSLATION_ENGINE || 'openai').toLowerCase();
const DEEPL_API_KEY = process.env.DEEPL_API_KEY;

if (!OPENAI_API_KEY) {
  console.warn('\n[!] OPENAI_API_KEY is not set. Transcription and translation will fail until you set it.\n');
}

// ---- Language catalog (code -> display name). Russian first (priority). ----
const LANGUAGES = {
  ru: 'Russian',
  en: 'English',
  ar: 'Arabic',
  he: 'Hebrew',
  uk: 'Ukrainian',
  am: 'Amharic',
  es: 'Spanish',
  fr: 'French',
  de: 'German',
  ro: 'Romanian',
  pt: 'Portuguese',
  it: 'Italian',
  tr: 'Turkish',
  zh: 'Chinese (Simplified)',
  hi: 'Hindi',
};

// ---- In-memory session store (single instance). ----
// sessionId -> { token, viewers: Set<ws>, createdAt, lastActivity }
const sessions = new Map();

function newId(bytes = 9) {
  return crypto.randomBytes(bytes).toString('base64url');
}

function createSession() {
  const sessionId = newId(9);
  const token = newId(12);
  sessions.set(sessionId, {
    token,
    viewers: new Set(),
    createdAt: Date.now(),
    lastActivity: Date.now(),
  });
  return { sessionId, token };
}

// Clean up idle sessions every 10 minutes (2h idle timeout).
setInterval(() => {
  const now = Date.now();
  for (const [id, s] of sessions) {
    if (now - s.lastActivity > 2 * 60 * 60 * 1000 && s.viewers.size === 0) {
      sessions.delete(id);
    }
  }
}, 10 * 60 * 1000);

// ------------------------- Transcription (OpenAI) -------------------------
async function transcribe(wavBuffer) {
  const form = new FormData();
  form.append('file', new Blob([wavBuffer], { type: 'audio/wav' }), 'audio.wav');
  form.append('model', STT_MODEL);
  form.append('language', SOURCE_LANG);
  form.append('response_format', 'json');

  const res = await fetch('https://api.openai.com/v1/audio/transcriptions', {
    method: 'POST',
    headers: { Authorization: `Bearer ${OPENAI_API_KEY}` },
    body: form,
  });
  if (!res.ok) {
    const t = await res.text();
    throw new Error(`STT ${res.status}: ${t.slice(0, 300)}`);
  }
  const data = await res.json();
  return (data.text || '').trim();
}

// ------------------------- Translation -------------------------
const translateCache = new Map(); // `${lang}::${text}` -> translated

async function translateOpenAI(text, targetName) {
  const res = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${OPENAI_API_KEY}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model: TRANSLATE_MODEL,
      temperature: 0,
      messages: [
        {
          role: 'system',
          content:
            `You are a professional simultaneous interpreter. Translate the user's text into ${targetName}. ` +
            `Output ONLY the translation, with no quotes, no notes, no transliteration, and no explanation. ` +
            `Preserve meaning, tone, names, and numbers. If the text is already in ${targetName}, return it unchanged.`,
        },
        { role: 'user', content: text },
      ],
    }),
  });
  if (!res.ok) {
    const t = await res.text();
    throw new Error(`Translate ${res.status}: ${t.slice(0, 200)}`);
  }
  const data = await res.json();
  return (data.choices?.[0]?.message?.content || '').trim();
}

async function translateDeepL(text, targetCode) {
  const host = DEEPL_API_KEY?.endsWith(':fx') ? 'api-free.deepl.com' : 'api.deepl.com';
  const params = new URLSearchParams();
  params.append('text', text);
  params.append('target_lang', targetCode.toUpperCase());
  params.append('source_lang', SOURCE_LANG.toUpperCase());
  const res = await fetch(`https://${host}/v2/translate`, {
    method: 'POST',
    headers: {
      Authorization: `DeepL-Auth-Key ${DEEPL_API_KEY}`,
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: params,
  });
  if (!res.ok) throw new Error(`DeepL ${res.status}`);
  const data = await res.json();
  return (data.translations?.[0]?.text || '').trim();
}

async function translate(text, langCode) {
  if (langCode === SOURCE_LANG) return text; // no translation needed
  const key = `${langCode}::${text}`;
  if (translateCache.has(key)) return translateCache.get(key);

  let out;
  if (TRANSLATION_ENGINE === 'deepl' && DEEPL_API_KEY) {
    try {
      out = await translateDeepL(text, langCode);
    } catch (e) {
      console.warn('DeepL failed, falling back to OpenAI:', e.message);
      out = await translateOpenAI(text, LANGUAGES[langCode] || langCode);
    }
  } else {
    out = await translateOpenAI(text, LANGUAGES[langCode] || langCode);
  }

  if (translateCache.size > 5000) translateCache.clear();
  translateCache.set(key, out);
  return out;
}

// ------------------------- Handle a speaker audio chunk -------------------------
async function handleAudioChunk(session, wavBuffer, speakerWs) {
  let hebrew;
  try {
    hebrew = await transcribe(wavBuffer);
  } catch (e) {
    console.error('Transcribe error:', e.message);
    return;
  }
  if (!hebrew || hebrew.length < 2) return;

  session.lastActivity = Date.now();
  const ts = Date.now();

  // Echo the recognized source text back to the speaker's own screen.
  if (speakerWs && speakerWs.readyState === speakerWs.OPEN) {
    speakerWs.send(JSON.stringify({ type: 'source', ts, text: hebrew }));
  }

  // Distinct languages currently requested by viewers.
  const wanted = new Set();
  for (const v of session.viewers) if (v.lang) wanted.add(v.lang);
  if (wanted.size === 0) return; // nobody watching

  // Translate each language once.
  const translations = {};
  await Promise.all(
    [...wanted].map(async (lang) => {
      try {
        translations[lang] = await translate(hebrew, lang);
      } catch (e) {
        console.error(`Translate(${lang}) error:`, e.message);
        translations[lang] = null;
      }
    })
  );

  // Push to each viewer in their language.
  for (const v of session.viewers) {
    if (v.readyState !== v.OPEN) continue;
    const text = translations[v.lang];
    if (text == null) continue;
    v.send(
      JSON.stringify({ type: 'segment', ts, source: hebrew, text, lang: v.lang })
    );
  }
}

// ------------------------- HTTP + WS wiring -------------------------
const app = express();
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

app.get('/api/languages', (_req, res) => res.json(LANGUAGES));

app.post('/api/session', (_req, res) => {
  const { sessionId, token } = createSession();
  res.json({ sessionId, token });
});

// Confirm a session exists (for viewer page).
app.get('/api/session/:id', (req, res) => {
  res.json({ exists: sessions.has(req.params.id) });
});

const server = http.createServer(app);
const wss = new WebSocketServer({ noServer: true });

server.on('upgrade', (req, socket, head) => {
  const url = new URL(req.url, 'http://x');
  const p = url.pathname;
  if (p === '/ws/speak' || p === '/ws/watch') {
    wss.handleUpgrade(req, socket, head, (ws) => {
      wss.emit('connection', ws, req, url);
    });
  } else {
    socket.destroy();
  }
});

wss.on('connection', (ws, req, url) => {
  const p = url.pathname;
  const sessionId = url.searchParams.get('s');
  const session = sessions.get(sessionId);

  if (!session) {
    ws.send(JSON.stringify({ type: 'error', message: 'session-not-found' }));
    ws.close();
    return;
  }

  if (p === '/ws/speak') {
    const token = url.searchParams.get('t');
    if (token !== session.token) {
      ws.send(JSON.stringify({ type: 'error', message: 'bad-token' }));
      ws.close();
      return;
    }
    ws.send(JSON.stringify({ type: 'ready', role: 'speaker' }));

    ws.on('message', (data, isBinary) => {
      if (isBinary) {
        // Fire and forget; ordering is best-effort.
        handleAudioChunk(session, data, ws);
      }
    });
    ws.on('close', () => {});
  } else if (p === '/ws/watch') {
    const lang = url.searchParams.get('lang') || 'ru';
    ws.lang = LANGUAGES[lang] ? lang : 'ru';
    session.viewers.add(ws);
    session.lastActivity = Date.now();
    ws.send(JSON.stringify({ type: 'ready', role: 'viewer', lang: ws.lang }));

    ws.on('message', (data) => {
      // Viewer can switch language on the fly.
      try {
        const msg = JSON.parse(data.toString());
        if (msg.type === 'setLang' && LANGUAGES[msg.lang]) {
          ws.lang = msg.lang;
          ws.send(JSON.stringify({ type: 'langSet', lang: msg.lang }));
        }
      } catch {}
    });
    ws.on('close', () => session.viewers.delete(ws));
  }
});

server.listen(PORT, () => {
  console.log(`\nLive translation server running on http://localhost:${PORT}`);
  console.log(`Engine: STT=${STT_MODEL}  Translate=${TRANSLATION_ENGINE === 'deepl' && DEEPL_API_KEY ? 'DeepL' : TRANSLATE_MODEL}  Source=${SOURCE_LANG}\n`);
});

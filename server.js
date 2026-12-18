import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const PRIMARY_MODEL = process.env.GEMINI_MODEL || 'gemini-3.8-flash';
const FALLBACK_MODEL = process.env.GEMINI_FALLBACK_MODEL || 'gemini-3.5-flash-lite';

const SYSTEM_INSTRUCTION =
  'És a LUMORA AI ("Uma inteligência. Infinitas possibilidades."), uma assistente de inteligência artificial profissional, clara, estratégica e elegante. Responde sempre em português natural e bem estruturado (salvo se o utilizador pedir outro idioma). Mantém coerência com o contexto da conversa.';

const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const RATE_LIMIT_MAX = 20;
const rateLimitStore = new Map();

function rateLimiter(req, res, next) {
  const ip = req.ip || req.socket.remoteAddress || 'unknown';
  const now = Date.now();
  const timestamps = (rateLimitStore.get(ip) || []).filter((t) => now - t < RATE_LIMIT_WINDOW_MS);

  if (timestamps.length >= RATE_LIMIT_MAX) {
    return res.status(429).json({
      error: 'Atingiu o limite temporário de pedidos (20 por minuto). Aguarde alguns segundos e tente novamente.'
    });
  }

  timestamps.push(now);
  rateLimitStore.set(ip, timestamps);
  next();
}

function buildGeminiContents(rawMessages) {
  if (!Array.isArray(rawMessages)) return [];

  const filtered = rawMessages
    .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
    .map((m) => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      text: m.content.trim().slice(0, 12000)
    }))
    .filter((m) => m.text.length > 0);

  const recent = filtered.slice(-24);
  const normalized = [];

  for (const item of recent) {
    if (normalized.length === 0 && item.role !== 'user') continue;
    const last = normalized[normalized.length - 1];
    if (last && last.role === item.role) {
      last.parts[0].text += '\n\n' + item.text;
    } else {
      normalized.push({ role: item.role, parts: [{ text: item.text }] });
    }
  }

  return normalized;
}

function mapGeminiError(error) {
  const msg = String(error?.message || '');
  const status = Number(error?.status || error?.code) || 500;

  if (msg.includes('API_KEY_INVALID') || status === 401 || status === 403) {
    return { status: 403, message: 'Chave da API Gemini inválida ou sem permissão. Verifique a variável GEMINI_API_KEY no servidor.' };
  }
  if (status === 429 || msg.includes('RESOURCE_EXHAUSTED') || msg.includes('quota')) {
    return { status: 429, message: 'Limite gratuito da API Gemini temporariamente atingido. Aguarde um momento antes de tentar novamente.' };
  }
  if (status === 503 || msg.includes('UNAVAILABLE') || msg.includes('overloaded')) {
    return { status: 503, message: 'Os servidores do Gemini estão temporariamente sobrecarregados. Tente novamente em instantes.' };
  }
  return { status: 500, message: 'Não foi possível obter resposta do modelo de IA neste momento.' };
}

app.use(express.json({ limit: '1mb' }));
app.use(express.static(path.join(__dirname, 'public')));

app.get('/api/health', (req, res) => {
  const configured = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim());
  res.json({
    ok: configured,
    model: PRIMARY_MODEL,
    message: configured ? 'Gemini ligado' : 'GEMINI_API_KEY não configurada no servidor'
  });
});

app.post('/api/chat', rateLimiter, async (req, res) => {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    return res.status(503).json({
      error: 'A chave GEMINI_API_KEY ainda não foi configurada no servidor.'
    });
  }

  const contents = buildGeminiContents(req.body?.messages);
  if (contents.length === 0 || contents[contents.length - 1].role !== 'user') {
    return res.status(400).json({ error: 'Envie uma mensagem válida para iniciar a conversa.' });
  }

  const ai = new GoogleGenAI({ apiKey });
  let clientClosed = false;
  req.on('close', () => {
    clientClosed = true;
  });

  async function tryStreamWithModel(modelName) {
    return ai.models.generateContentStream({
      model: modelName,
      contents,
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
        temperature: 0.7,
        maxOutputTokens: 2048
      }
    });
  }

  let activeModel = PRIMARY_MODEL;
  let stream;

  try {
    stream = await tryStreamWithModel(PRIMARY_MODEL);
  } catch (primaryError) {
    const mapped = mapGeminiError(primaryError);
    if ((mapped.status === 503 || mapped.status === 429 || mapped.status === 404) && FALLBACK_MODEL !== PRIMARY_MODEL) {
      try {
        activeModel = FALLBACK_MODEL;
        stream = await tryStreamWithModel(FALLBACK_MODEL);
      } catch (fallbackError) {
        const errInfo = mapGeminiError(fallbackError);
        return res.status(errInfo.status).json({ error: errInfo.message });
      }
    } else {
      return res.status(mapped.status).json({ error: mapped.message });
    }
  }

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  try {
    for await (const chunk of stream) {
      if (clientClosed) break;
      const text = chunk?.text;
      if (text) {
        res.write(`data: ${JSON.stringify({ text })}\n\n`);
      }
    }
    if (!clientClosed) {
      res.write(`data: ${JSON.stringify({ done: true, model: activeModel })}\n\n`);
      res.end();
    }
  } catch (streamError) {
    if (!clientClosed) {
      const errInfo = mapGeminiError(streamError);
      res.write(`data: ${JSON.stringify({ error: errInfo.message })}\n\n`);
      res.end();
    }
  }
});

app.listen(PORT, () => {
  console.log(`LUMORA AI ativa na porta ${PORT} (modelo: ${PRIMARY_MODEL})`);
});

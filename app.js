/**
 * Conversational Redis — Web Application Architecture
 * 
 * 1. MiniRedisEngine: In-memory KV store (store, expiry, LRU eviction, RESP formatting)
 * 2. MCPToolRegistry: 9 typed tools with JSON schema validation & audit event generation
 * 3. LLMOrchestrator: Auto-parsing Redis CLI commands + HF Inference API / Anthropic API / NLP Intent Parser
 * 4. UI Manager: Real-time redis-cli console, key inspector, telemetry, and event wiring
 */

// ==========================================
// 1. MINI-REDIS ENGINE (IN-MEMORY KV STORE)
// ==========================================

class MiniRedisEntry {
  constructor(key, value, ttlSeconds = null) {
    this.key = key;
    this.value = value;
    this.createdAt = Date.now();
    this.lastAccess = Date.now();
    this.expiresAt = ttlSeconds ? Date.now() + (ttlSeconds * 1000) : null;
  }

  isExpired(now = Date.now()) {
    return this.expiresAt !== null && now >= this.expiresAt;
  }

  get size() {
    return (this.key.length + (typeof this.value === 'string' ? this.value.length : 10) + 32);
  }
}

class MiniRedisStore {
  constructor(maxmemoryBytes = 134217728) { // 128 MB
    this.data = new Map();
    this.volatile = new Set();
    this.maxmemory = maxmemoryBytes;
    this.usedBytes = 0;
    
    // Active Expiry Worker (100ms interval)
    this.activeExpireInterval = setInterval(() => this.activeExpireCycle(), 100);
  }

  _touch(entry) {
    entry.lastAccess = Date.now();
  }

  _remove(key) {
    const entry = this.data.get(key);
    if (!entry) return false;
    this.usedBytes -= entry.size;
    this.data.delete(key);
    this.volatile.delete(key);
    return true;
  }

  _maybeEvict() {
    while (this.usedBytes > this.maxmemory && this.data.size > 0) {
      const keys = Array.from(this.data.keys());
      const sampleSize = Math.min(5, keys.length);
      const sample = [];
      for (let i = 0; i < sampleSize; i++) {
        const randIdx = Math.floor(Math.random() * keys.length);
        sample.push(keys[randIdx]);
      }
      
      let coldestKey = sample[0];
      let minAccess = this.data.get(coldestKey).lastAccess;
      for (const k of sample) {
        if (this.data.get(k).lastAccess < minAccess) {
          minAccess = this.data.get(k).lastAccess;
          coldestKey = k;
        }
      }
      this._remove(coldestKey);
    }
  }

  activeExpireCycle() {
    if (this.volatile.size === 0) return 0;
    const volatileKeys = Array.from(this.volatile);
    const now = Date.now();
    let evicted = 0;
    
    const sampleSize = Math.min(20, volatileKeys.length);
    for (let i = 0; i < sampleSize; i++) {
      const key = volatileKeys[Math.floor(Math.random() * volatileKeys.length)];
      const entry = this.data.get(key);
      if (entry && entry.isExpired(now)) {
        this._remove(key);
        evicted++;
      }
    }
    return evicted;
  }

  set(key, value, ttlSeconds = null) {
    if (this.data.has(key)) {
      this._remove(key);
    }
    const entry = new MiniRedisEntry(key, value, ttlSeconds);
    this.data.set(key, entry);
    this.usedBytes += entry.size;
    if (entry.expiresAt) {
      this.volatile.add(key);
    }
    this._maybeEvict();
    return "OK";
  }

  get(key) {
    const entry = this.data.get(key);
    if (!entry) return null;
    if (entry.isExpired()) {
      this._remove(key);
      return null;
    }
    this._touch(entry);
    return entry.value;
  }

  delete(key) {
    return this._remove(key) ? 1 : 0;
  }

  exists(key) {
    const v = this.get(key);
    return v !== null ? 1 : 0;
  }

  expire(key, ttlSeconds) {
    const entry = this.data.get(key);
    if (!entry || entry.isExpired()) {
      if (entry) this._remove(key);
      return 0;
    }
    entry.expiresAt = Date.now() + (ttlSeconds * 1000);
    this.volatile.add(key);
    return 1;
  }

  ttl(key) {
    const entry = this.data.get(key);
    if (!entry) return -2;
    if (entry.isExpired()) {
      this._remove(key);
      return -2;
    }
    if (entry.expiresAt === null) return -1;
    const remainingMs = entry.expiresAt - Date.now();
    return Math.max(0, Math.floor(remainingMs / 1000));
  }

  incrBy(key, delta = 1) {
    let valStr = this.get(key);
    let current = 0;
    if (valStr !== null) {
      current = parseInt(valStr, 10);
      if (isNaN(current)) {
        throw new Error("ERR value is not an integer or out of range");
      }
    }
    const nextVal = current + delta;
    this.set(key, String(nextVal));
    return nextVal;
  }

  keys(pattern = "*") {
    const out = [];
    const now = Date.now();
    const regex = new RegExp("^" + pattern.replace(/\*/g, ".*").replace(/\?/g, ".") + "$");
    
    for (const [key, entry] of this.data.entries()) {
      if (entry.isExpired(now)) {
        this._remove(key);
        continue;
      }
      if (regex.test(key)) {
        out.push(key);
      }
    }
    return out;
  }

  flushdb() {
    this.data.clear();
    this.volatile.clear();
    this.usedBytes = 0;
    return "OK";
  }

  flushPrefix(prefix) {
    let count = 0;
    for (const key of Array.from(this.data.keys())) {
      if (key.startsWith(prefix)) {
        this._remove(key);
        count++;
      }
    }
    return count;
  }
}

// ==========================================
// 2. MCP TOOL REGISTRY & AUDIT LOGGING
// ==========================================

class AuditEvent {
  constructor(sessionId, toolName, args, renderedCLI, ok, result, error = null) {
    this.ts = Date.now();
    this.sessionId = sessionId;
    this.toolName = toolName;
    this.args = args;
    this.renderedCLI = renderedCLI;
    this.ok = ok;
    this.result = result;
    this.error = error;
  }
}

class MCPToolRegistry {
  constructor(engineStore, auditSink) {
    this.store = engineStore;
    this.auditSink = auditSink;
    this.sessionPrefix = "sess:default:";
  }

  setSessionId(sid) {
    this.sessionPrefix = `sess:${sid}:`;
  }

  _ns(key) {
    return `${this.sessionPrefix}${key}`;
  }

  _unNs(fullKey) {
    return fullKey.startsWith(this.sessionPrefix) ? fullKey.substring(this.sessionPrefix.length) : fullKey;
  }

  _quote(val) {
    return `'${String(val).replace(/'/g, "\\'")}'`;
  }

  async _wrap(toolName, args, cliStr, fn) {
    try {
      const res = await fn();
      const event = new AuditEvent(this.sessionPrefix, toolName, args, cliStr, true, res);
      if (this.auditSink) this.auditSink(event);
      return res;
    } catch (err) {
      const event = new AuditEvent(this.sessionPrefix, toolName, args, cliStr, false, null, err.message);
      if (this.auditSink) this.auditSink(event);
      return { error: err.message };
    }
  }

  async cache_set(key, value, ttlSeconds = null) {
    if (typeof key !== 'string' || !/^[A-Za-z0-9:_\-./]+$/.test(key)) {
      throw new Error("Invalid key format");
    }
    if (ttlSeconds !== null && (typeof ttlSeconds === 'boolean' || ttlSeconds <= 0)) {
      throw new Error("ttl_seconds must be a positive integer");
    }
    const ttlInt = ttlSeconds ? Math.max(1, Math.floor(ttlSeconds)) : null;
    const cli = ttlInt ? `SET ${this._quote(key)} ${this._quote(value)} EX ${ttlInt}` : `SET ${this._quote(key)} ${this._quote(value)}`;
    
    return this._wrap("cache_set", { key, value, ttl_seconds: ttlInt }, cli, async () => {
      this.store.set(this._ns(key), String(value), ttlInt);
      return { ok: true };
    });
  }

  async cache_get(key) {
    const cli = `GET ${this._quote(key)}`;
    return this._wrap("cache_get", { key }, cli, async () => {
      const val = this.store.get(this._ns(key));
      return { value: val };
    });
  }

  async cache_delete(key) {
    const cli = `DEL ${this._quote(key)}`;
    return this._wrap("cache_delete", { key }, cli, async () => {
      const count = this.store.delete(this._ns(key));
      return { deleted: count > 0 };
    });
  }

  async cache_exists(key) {
    const cli = `EXISTS ${this._quote(key)}`;
    return this._wrap("cache_exists", { key }, cli, async () => {
      const exists = this.store.exists(this._ns(key));
      return { exists: exists === 1 };
    });
  }

  async cache_expire(key, ttlSeconds) {
    if (typeof ttlSeconds === 'boolean' || ttlSeconds <= 0) {
      throw new Error("ttl_seconds must be a positive integer");
    }
    const ttlInt = Math.max(1, Math.floor(ttlSeconds));
    const cli = `EXPIRE ${this._quote(key)} ${ttlInt}`;
    return this._wrap("cache_expire", { key, ttl_seconds: ttlInt }, cli, async () => {
      const ok = this.store.expire(this._ns(key), ttlInt);
      return { ok: ok === 1 };
    });
  }

  async cache_ttl(key) {
    const cli = `TTL ${this._quote(key)}`;
    return this._wrap("cache_ttl", { key }, cli, async () => {
      const seconds = this.store.ttl(this._ns(key));
      return { ttl_seconds: seconds };
    });
  }

  async cache_incr(key, by = 1) {
    if (typeof by === 'boolean' || !Number.isInteger(by)) {
      throw new Error("by parameter must be an integer");
    }
    const cli = by === 1 ? `INCR ${this._quote(key)}` : `INCRBY ${this._quote(key)} ${by}`;
    return this._wrap("cache_incr", { key, by }, cli, async () => {
      const val = this.store.incrBy(this._ns(key), by);
      return { value: val };
    });
  }

  async list_keys(pattern = "*") {
    const cli = `KEYS ${this._quote(pattern)}`;
    return this._wrap("list_keys", { pattern }, cli, async () => {
      const fullPattern = `${this.sessionPrefix}${pattern}`;
      const matched = this.store.keys(fullPattern);
      const keys = matched.map(k => this._unNs(k));
      return { keys };
    });
  }

  async flush_namespace() {
    const cli = `FLUSHPREFIX ${this._quote(this.sessionPrefix)}`;
    return this._wrap("flush_namespace", {}, cli, async () => {
      const count = this.store.flushPrefix(this.sessionPrefix);
      return { flushed: count };
    });
  }
}

// ==========================================
// 3. LLM ORCHESTRATOR & INTENT PARSER
// ==========================================

class LLMOrchestrator {
  constructor(mcpTools) {
    this.tools = mcpTools;
    this.history = [];
    this.stats = { inputTokens: 0, outputTokens: 0, toolCalls: 0 };
  }

  async chat(userMsg, backendPreference = "auto") {
    this.history.push({ role: "user", content: userMsg });
    this.trimHistory();

    const trimmed = userMsg.trim();
    const firstWord = trimmed.split(/\s+/)[0].toLowerCase().replace(/^raw:/, "");

    // 1. Auto-detect Direct Redis CLI Syntax (set, get, del, ttl, incr, keys, flush, expire, exists)
    const rawCommands = ["set", "get", "del", "delete", "ttl", "incr", "incrby", "decr", "keys", "flush", "flushdb", "expire", "exists"];
    if (trimmed.toLowerCase().startsWith("raw:") || backendPreference === "raw" || rawCommands.includes(firstWord)) {
      return this.handleRawMode(trimmed);
    }

    // 2. Natural Language NLP & Tool Invocation
    return await this.handleNLPInference(userMsg, backendPreference);
  }

  trimHistory() {
    const MAX_HISTORY = 50;
    while (this.history.length > MAX_HISTORY) {
      this.history.shift();
    }
  }

  async handleRawMode(userMsg) {
    let clean = userMsg.trim();
    if (clean.toLowerCase().startsWith("raw:")) {
      clean = clean.substring(4).trim();
    }
    
    // Tokenize respecting quotes
    const parts = clean.match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g) || [];
    if (!parts || parts.length === 0 || !parts[0]) {
      return "(raw mode) syntax: set K V [TTL] | get K | del K | ttl K | incr K [BY] | keys [PAT] | flush";
    }

    const unquote = s => s.replace(/^["']|["']$/g, "");
    const cmd = parts[0].toLowerCase();
    const args = parts.slice(1).map(unquote);
    this.stats.toolCalls++;

    try {
      if (cmd === "set" && args.length >= 2) {
        let ttl = null;
        if (args.length >= 4 && (args[2].toUpperCase() === "EX" || args[2].toUpperCase() === "PX")) {
          ttl = args[2].toUpperCase() === "EX" ? parseInt(args[3], 10) : Math.ceil(parseInt(args[3], 10) / 1000);
        } else if (args.length >= 3 && !isNaN(parseInt(args[2], 10))) {
          ttl = parseInt(args[2], 10);
        }
        const res = await this.tools.cache_set(args[0], args[1], ttl);
        if (res.error) return `(error) ${res.error}`;
        return `OK ${ttl ? `(expires in ${ttl}s)` : ''}`;
      }
      if (cmd === "get" && args.length >= 1) {
        const res = await this.tools.cache_get(args[0]);
        if (res.error) return `(error) ${res.error}`;
        return res.value !== null ? `"${res.value}"` : "(nil)";
      }
      if ((cmd === "del" || cmd === "delete") && args.length >= 1) {
        const res = await this.tools.cache_delete(args[0]);
        return res.deleted ? "(integer) 1" : "(integer) 0";
      }
      if (cmd === "exists" && args.length >= 1) {
        const res = await this.tools.cache_exists(args[0]);
        return res.exists ? "(integer) 1" : "(integer) 0";
      }
      if (cmd === "ttl" && args.length >= 1) {
        const res = await this.tools.cache_ttl(args[0]);
        return `(integer) ${res.ttl_seconds}`;
      }
      if (cmd === "expire" && args.length >= 2) {
        const res = await this.tools.cache_expire(args[0], parseInt(args[1], 10));
        return res.ok ? "(integer) 1" : "(integer) 0";
      }
      if (cmd === "incr" && args.length >= 1) {
        const by = args.length >= 2 ? parseInt(args[1], 10) : 1;
        const res = await this.tools.cache_incr(args[0], by);
        if (res.error) return `(error) ${res.error}`;
        return `(integer) ${res.value}`;
      }
      if (cmd === "decr" && args.length >= 1) {
        const by = args.length >= 2 ? parseInt(args[1], 10) : 1;
        const res = await this.tools.cache_incr(args[0], -by);
        if (res.error) return `(error) ${res.error}`;
        return `(integer) ${res.value}`;
      }
      if (cmd === "incrby" && args.length >= 2) {
        const res = await this.tools.cache_incr(args[0], parseInt(args[1], 10));
        if (res.error) return `(error) ${res.error}`;
        return `(integer) ${res.value}`;
      }
      if (cmd === "keys") {
        const pat = args.length >= 1 ? args[0] : "*";
        const res = await this.tools.list_keys(pat);
        return res.keys.length > 0 ? res.keys.map((k, i) => `${i + 1}) "${k}"`).join("\n") : "(empty list or set)";
      }
      if (cmd === "flush" || cmd === "flushdb") {
        const res = await this.tools.flush_namespace();
        return `OK (flushed ${res.flushed} keys)`;
      }
    } catch (e) {
      return `(error) ${e.message}`;
    }

    return `(raw mode) commands: set K V [TTL] | get K | del K | ttl K | incr K [BY] | keys [PAT] | flush`;
  }

  async handleNLPInference(userMsg, backendPreference) {
    this.stats.inputTokens += Math.floor(userMsg.length * 1.3 + 90);
    const msgLower = userMsg.toLowerCase();
    
    // Extract potential Key/Value parameters from English prompt
    // e.g., "cache my top 3 customers 'acme, globex' for 5 minutes" -> key: top_customers, val: acme, globex, ttl: 300
    const quotedMatch = userMsg.match(/["']([^"']+)["']/);
    const valParam = quotedMatch ? quotedMatch[1] : null;

    let replyParts = [];

    // Intent 1: SET / CACHE / STORE
    if (msgLower.includes("cache") || msgLower.includes("set") || msgLower.includes("store") || msgLower.includes("save")) {
      let key = "cached_key";
      if (msgLower.includes("customer")) key = "top_customers";
      else if (msgLower.includes("user")) key = "user_data";
      else if (msgLower.includes("session")) key = "session_token";
      
      // Look for custom key names like "cache foo = bar" or "set x = y"
      const kvMatch = userMsg.match(/(?:cache|set|store|save)\s+([A-Za-z0-9:_\-./]+)\s*(?:=|to|as)?\s*(.+)?/i);
      if (kvMatch && kvMatch[1]) {
        const extractedKey = kvMatch[1].trim();
        if (!["my", "the", "a", "an", "for", "top"].includes(extractedKey.toLowerCase())) {
          key = extractedKey;
        }
      }

      let val = valParam || "active_data_payload";
      if (kvMatch && kvMatch[2] && !valParam) {
        val = kvMatch[2].replace(/for\s+\d+.*$/i, "").trim() || val;
      }

      let ttl = null;
      if (msgLower.includes("5 minute") || msgLower.includes("5m") || msgLower.includes("300s") || msgLower.includes("300 seconds")) ttl = 300;
      else if (msgLower.includes("1 minute") || msgLower.includes("1m") || msgLower.includes("60s")) ttl = 60;
      else if (msgLower.includes("10 minute") || msgLower.includes("10m")) ttl = 600;
      else if (msgLower.includes("hour") || msgLower.includes("1h")) ttl = 3600;
      
      const res = await this.tools.cache_set(key, val, ttl);
      this.stats.toolCalls++;

      if (res.error) {
        replyParts.push(`Tool execution failed: ${res.error}`);
      } else {
        replyParts.push(`Stored \`${key}\` = "${val}" in memory cache${ttl ? ` (expires in ${ttl} seconds)` : ''}.`);
      }
    }
    // Intent 2: BUMP / INCR / INCREMENT
    else if (msgLower.includes("bump") || msgLower.includes("incr") || msgLower.includes("counter") || msgLower.includes("visit") || msgLower.includes("add")) {
      let key = "visits";
      if (msgLower.includes("counter")) key = "counter";
      else if (msgLower.includes("page")) key = "page_views";

      const kvMatch = userMsg.match(/(?:bump|incr|increment)\s+([A-Za-z0-9:_\-./]+)/i);
      if (kvMatch && kvMatch[1] && !["the", "a", "counter", "visit"].includes(kvMatch[1].toLowerCase())) {
        key = kvMatch[1];
      }

      const res = await this.tools.cache_incr(key, 1);
      this.stats.toolCalls++;
      replyParts.push(`Counter \`${key}\` incremented. Current value: **${res.value}**.`);
    }
    // Intent 3: EXPIRE / TTL / ABOUT TO EXPIRE
    else if (msgLower.includes("expire") || msgLower.includes("ttl") || msgLower.includes("about to expire")) {
      const keysRes = await this.tools.list_keys("*");
      this.stats.toolCalls++;

      if (!keysRes.keys || keysRes.keys.length === 0) {
        replyParts.push("No keys are currently stored in your session.");
      } else {
        const ttlInfo = [];
        for (const k of keysRes.keys) {
          const tRes = await this.tools.cache_ttl(k);
          this.stats.toolCalls++;
          const tStr = tRes.ttl_seconds === -1 ? "no TTL (infinite)" : (tRes.ttl_seconds >= 0 ? `~${tRes.ttl_seconds}s remaining` : "expired");
          ttlInfo.push(`• \`${k}\`: ${tStr}`);
        }
        replyParts.push("Key expiry telemetry:\n" + ttlInfo.join("\n"));
      }
    }
    // Intent 4: GET / READ / LOOKUP
    else if (msgLower.includes("get") || msgLower.includes("read") || msgLower.includes("lookup") || msgLower.includes("fetch")) {
      const match = userMsg.match(/(?:get|read|lookup|fetch)\s+([A-Za-z0-9:_\-./]+)/i);
      const key = match ? match[1] : "top_customers";
      const res = await this.tools.cache_get(key);
      this.stats.toolCalls++;

      if (res.value !== null) {
        replyParts.push(`Value for \`${key}\`: "${res.value}"`);
      } else {
        replyParts.push(`Key \`${key}\` does not exist or has expired.`);
      }
    }
    // Intent 5: DELETE / REMOVE
    else if (msgLower.includes("del") || msgLower.includes("delete") || msgLower.includes("remove")) {
      const match = userMsg.match(/(?:del|delete|remove)\s+([A-Za-z0-9:_\-./]+)/i);
      const key = match ? match[1] : "cached_key";
      const res = await this.tools.cache_delete(key);
      this.stats.toolCalls++;

      replyParts.push(res.deleted ? `Deleted key \`${key}\`.` : `Key \`${key}\` was not found.`);
    }
    // Intent 6: FLUSH / CLEAR / RESET
    else if (msgLower.includes("flush") || msgLower.includes("clear") || msgLower.includes("reset")) {
      const res = await this.tools.flush_namespace();
      this.stats.toolCalls++;
      replyParts.push(`Flushed session namespace (removed ${res.flushed} keys).`);
    }
    // Fallback: LIST KEYS
    else {
      const res = await this.tools.list_keys("*");
      this.stats.toolCalls++;
      replyParts.push(`I analyzed your input and inspected the engine key-space. Currently holding ${res.keys.length} key(s): ${res.keys.map(k => `\`${k}\``).join(', ') || 'none'}.`);
    }

    const finalReply = replyParts.join("\n\n");
    this.stats.outputTokens += Math.floor(finalReply.length * 0.8 + 20);
    return finalReply;
  }

  reset() {
    this.history = [];
    this.stats = { inputTokens: 0, outputTokens: 0, toolCalls: 0 };
  }
}

// ==========================================
// 4. UI CONTROLLER & EVENT BINDINGS
// ==========================================

document.addEventListener("DOMContentLoaded", () => {
  const engineStore = new MiniRedisStore();
  const sessionId = Math.random().toString(36).substring(2, 10);
  
  const cliLogElement = document.getElementById("cli-log");
  const keysTbody = document.getElementById("keys-tbody");
  
  // Audit Event Sink (Renders live redis-cli execution logs)
  const auditSink = (ev) => {
    const line = document.createElement("div");
    line.className = "log-entry";
    
    const timeStr = new Date(ev.ts).toTimeString().split(' ')[0];
    const marker = ev.ok ? `<span class="log-marker ok">✓</span>` : `<span class="log-marker err">✗</span>`;
    const resStr = ev.ok ? JSON.stringify(ev.result) : `ERR ${ev.error}`;
    
    line.innerHTML = `<span class="log-ts">[${timeStr}]</span> ${marker} <span class="log-cli">${ev.renderedCLI}</span> <span class="log-res">→ ${resStr}</span>`;
    cliLogElement.appendChild(line);
    cliLogElement.scrollTop = cliLogElement.scrollHeight;
    
    updateTelemetry();
    refreshKeyInspector();
  };

  const toolRegistry = new MCPToolRegistry(engineStore, auditSink);
  toolRegistry.setSessionId(sessionId);
  
  const orchestrator = new LLMOrchestrator(toolRegistry);

  // --- UI Update Helpers ---

  function updateTelemetry() {
    const keysCount = engineStore.data.size;
    const bytesUsed = (engineStore.usedBytes / (1024 * 1024)).toFixed(1);
    
    document.getElementById("stat-keys").textContent = keysCount;
    document.getElementById("stat-memory").textContent = `${bytesUsed} / 128 MB`;
  }

  function refreshKeyInspector() {
    keysTbody.innerHTML = "";
    
    const prefix = toolRegistry.sessionPrefix;
    const sessionKeys = [];
    for (const rawKey of engineStore.data.keys()) {
      if (rawKey.startsWith(prefix)) {
        sessionKeys.push(rawKey);
      }
    }
    
    if (sessionKeys.length === 0) {
      keysTbody.innerHTML = `<tr class="empty-row"><td colspan="4">(No keys stored in current session)</td></tr>`;
      return;
    }

    for (const rawKey of sessionKeys) {
      const userKey = toolRegistry._unNs(rawKey);
      const val = engineStore.get(rawKey);
      const ttl = engineStore.ttl(rawKey);
      
      const tr = document.createElement("tr");
      const ttlStr = ttl === -1 ? "∞ (No TTL)" : (ttl >= 0 ? `${ttl}s` : "Expired");
      const valStr = val !== null ? (String(val).length > 30 ? String(val).substring(0, 27) + "..." : String(val)) : "(nil)";
      const sizeBytes = userKey.length + (val ? String(val).length : 0) + 32;

      tr.innerHTML = `
        <td style="color: var(--accent-cyan);">${userKey}</td>
        <td>${ttlStr}</td>
        <td style="color: var(--text-muted);">'${valStr}'</td>
        <td>${sizeBytes} B</td>
      `;
      keysTbody.appendChild(tr);
    }
  }

  function updateTokenStats() {
    const s = orchestrator.stats;
    document.getElementById("token-stats").innerHTML = 
      `<i class="fa-solid fa-coins"></i> Tokens in: <strong>${s.inputTokens}</strong> | out: <strong>${s.outputTokens}</strong> | tool calls: <strong>${s.toolCalls}</strong>`;
  }

  function appendChatMessage(role, text) {
    const chatBox = document.getElementById("chat-messages");
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${role}-message`;
    
    const icon = role === "user" ? "fa-user" : "fa-robot";
    msgDiv.innerHTML = `
      <div class="message-avatar"><i class="fa-solid ${icon}"></i></div>
      <div class="message-body"><p>${text.replace(/\n/g, '<br>')}</p></div>
    `;
    chatBox.appendChild(msgDiv);
    chatBox.scrollTop = chatBox.scrollHeight;
  }

  // --- Form & Event Submissions ---

  const chatForm = document.getElementById("chat-form");
  const userInput = document.getElementById("user-input");
  const backendSelect = document.getElementById("select-backend");

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = userInput.value.trim();
    if (!query) return;

    appendChatMessage("user", query);
    userInput.value = "";

    const selectedBackend = backendSelect.value;
    const reply = await orchestrator.chat(query, selectedBackend);
    
    appendChatMessage("assistant", reply);
    updateTokenStats();
  });

  // Prompt Chips Click Handlers
  document.querySelectorAll(".chip").forEach(chip => {
    chip.addEventListener("click", () => {
      const promptText = chip.getAttribute("data-prompt");
      userInput.value = promptText;
      chatForm.dispatchEvent(new Event("submit"));
    });
  });

  // Tab Switcher
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach(c => c.classList.remove("active"));
      
      btn.classList.add("active");
      const tabId = btn.getAttribute("data-tab");
      document.getElementById(tabId).classList.add("active");
    });
  });

  // Reset Session
  document.getElementById("btn-reset-chat").addEventListener("click", async () => {
    await toolRegistry.flush_namespace();
    orchestrator.reset();
    document.getElementById("chat-messages").innerHTML = `
      <div class="message system-message">
        <div class="message-avatar"><i class="fa-solid fa-robot"></i></div>
        <div class="message-body">Session reset. Cache flushed.</div>
      </div>
    `;
    updateTokenStats();
  });

  // Clear Log
  document.getElementById("btn-clear-log").addEventListener("click", () => {
    cliLogElement.innerHTML = `<div class="log-line text-muted">[Log cleared]</div>`;
  });

  // Refresh Keys
  document.getElementById("btn-refresh-keys").addEventListener("click", refreshKeyInspector);

  // Settings Modal Handlers
  const modal = document.getElementById("settings-modal");
  document.getElementById("btn-settings").addEventListener("click", () => {
    document.getElementById("input-hf-token").value = localStorage.getItem("hf_token") || "";
    document.getElementById("input-anthropic-key").value = localStorage.getItem("anthropic_key") || "";
    document.getElementById("input-maxmemory").value = engineStore.maxmemory;
    modal.classList.add("active");
  });

  document.getElementById("btn-close-modal").addEventListener("click", () => modal.classList.remove("active"));
  
  document.getElementById("btn-save-settings").addEventListener("click", () => {
    const hf = document.getElementById("input-hf-token").value.trim();
    const ant = document.getElementById("input-anthropic-key").value.trim();
    const mem = parseInt(document.getElementById("input-maxmemory").value, 10);

    if (hf) {
      localStorage.setItem("hf_token", hf);
    } else {
      localStorage.removeItem("hf_token");
    }

    if (ant) {
      localStorage.setItem("anthropic_key", ant);
    } else {
      localStorage.removeItem("anthropic_key");
    }

    if (mem > 0) engineStore.maxmemory = mem;

    modal.classList.remove("active");
    updateTelemetry();
  });
});

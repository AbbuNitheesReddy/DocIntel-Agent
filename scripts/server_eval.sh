#!/usr/bin/env bash
# DocIntel Agent — server evaluation script
# Run from project root: bash scripts/server_eval.sh
# Paste full output back for review.

set -uo pipefail

API="${API_BASE_URL:-http://localhost:8000}"
OLLAMA="${OLLAMA_BASE_URL:-http://localhost:11434}"
PASS=0
FAIL=0
SKIP=0

pass() { echo "  [PASS] $1"; PASS=$((PASS + 1)); }
fail() { echo "  [FAIL] $1"; FAIL=$((FAIL + 1)); }
skip() { echo "  [SKIP] $1"; SKIP=$((SKIP + 1)); }

section() { echo ""; echo "=== $1 ==="; }

section "1. GPU / CUDA"
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  pass "nvidia-smi available"
else
  fail "nvidia-smi not found"
fi

section "2. Ollama"
if curl -sf "${OLLAMA}/api/tags" >/dev/null 2>&1; then
  pass "Ollama reachable at ${OLLAMA}"
  echo "  Models:"
  curl -s "${OLLAMA}/api/tags" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for m in data.get('models', []):
    print('   -', m.get('name'))
" 2>/dev/null || curl -s "${OLLAMA}/api/tags"
else
  fail "Ollama not reachable at ${OLLAMA}"
fi

section "3. API health"
HEALTH=$(curl -sf "${API}/health" 2>/dev/null || echo "")
if [ -n "$HEALTH" ]; then
  pass "GET /health"
  echo "  $HEALTH"
else
  fail "GET /health — is 'python run.py' running?"
fi

section "4. API ready"
if curl -sf "${API}/ready" >/dev/null 2>&1; then
  pass "GET /ready"
else
  fail "GET /ready"
fi

section "5. Session"
SESSION=$(curl -sf -X POST "${API}/sessions" 2>/dev/null || echo "")
if echo "$SESSION" | grep -q session_id; then
  pass "POST /sessions"
  SID=$(echo "$SESSION" | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])" 2>/dev/null)
  echo "  session_id=$SID"
else
  fail "POST /sessions"
  SID=""
fi

section "6. Documents list"
DOCS=$(curl -sf "${API}/documents" 2>/dev/null || echo "[]")
COUNT=$(echo "$DOCS" | python3 -c "import sys,json; print(len(json.load(sys.stdin)))" 2>/dev/null || echo "?")
pass "GET /documents — count=$COUNT"

section "7. Web scrape (single URL)"
SCRAPE=$(curl -sf -X POST "${API}/documents/scrape" \
  -H "Content-Type: application/json" \
  -d '{"url":"https://en.wikipedia.org/wiki/Retrieval-augmented_generation"}' \
  --max-time 120 2>/dev/null || echo "")
if echo "$SCRAPE" | grep -q document_id; then
  pass "POST /documents/scrape"
  echo "  $(echo "$SCRAPE" | python3 -c "import sys,json; r=json.load(sys.stdin)['results'][0]; print(r['title'], r['chunk_count'], 'chunks')" 2>/dev/null)"
else
  fail "POST /documents/scrape"
  echo "  Response: ${SCRAPE:0:200}"
fi

section "8. Agent query (requires LLM)"
if [ -n "$SID" ]; then
  QUERY=$(curl -sf -X POST "${API}/agent/query" \
    -H "Content-Type: application/json" \
    -d "{\"question\":\"What is retrieval-augmented generation in one sentence?\",\"session_id\":\"${SID}\",\"mode\":\"agent\"}" \
    --max-time 180 2>/dev/null || echo "")
  if echo "$QUERY" | grep -q '"answer"'; then
    pass "POST /agent/query (agent mode)"
    echo "$QUERY" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print('  answer:', d.get('answer','')[:200])
print('  sources:', len(d.get('sources',[])))
print('  iterations:', d.get('iterations'))
" 2>/dev/null
  else
    fail "POST /agent/query — LLM may be down or model not pulled"
    echo "  Response: ${QUERY:0:300}"
  fi
else
  skip "POST /agent/query — no session"
fi

section "9. RAG query"
if [ -n "$SID" ]; then
  RAG=$(curl -sf -X POST "${API}/agent/query" \
    -H "Content-Type: application/json" \
    -d "{\"question\":\"List two benefits of RAG.\",\"session_id\":\"${SID}\",\"mode\":\"rag\"}" \
    --max-time 180 2>/dev/null || echo "")
  if echo "$RAG" | grep -q '"answer"'; then
    pass "POST /agent/query (rag mode)"
  else
    fail "POST /agent/query (rag mode)"
    echo "  Response: ${RAG:0:300}"
  fi
else
  skip "RAG query — no session"
fi

section "10. Knowledge sources"
SRC=$(curl -sf "${API}/sources" 2>/dev/null || echo "")
if echo "$SRC" | grep -q wikipedia; then
  pass "GET /sources"
  echo "$SRC" | python3 -c "
import sys, json
data = json.load(sys.stdin)
for s in data.get('sources', []):
    print(f'   - {s[\"name\"]}: {s[\"description\"]}')
" 2>/dev/null
else
  fail "GET /sources"
fi

section "11. Multi-source search (arXiv + Wikipedia)"
MS=$(curl -sf -X POST "${API}/documents/scrape/sources" \
  -H "Content-Type: application/json" \
  -d '{"query":"retrieval augmented generation","sources":["wikipedia","arxiv"],"max_per_source":1}' \
  --max-time 120 2>/dev/null || echo "")
if echo "$MS" | grep -q '"results"'; then
  pass "POST /documents/scrape/sources"
  echo "$MS" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print('  message:', d.get('message',''))
for r in d.get('results', []):
    print(f'   - [{r.get(\"source\",\"?\")}] {r[\"title\"][:80]} ({r[\"chunk_count\"]} chunks)')
" 2>/dev/null
else
  fail "POST /documents/scrape/sources"
  echo "  Response: ${MS:0:300}"
fi

section "12. Unit tests (optional)"
if command -v pytest &>/dev/null; then
  if LLM_API_KEY=ollama LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen3:14b pytest -q --tb=short 2>&1 | tail -10; then
    pass "pytest suite"
  else
    fail "pytest suite"
  fi
else
  skip "pytest not installed in PATH"
fi

section "SUMMARY"
echo "  Passed: $PASS | Failed: $FAIL | Skipped: $SKIP"
if [ "$FAIL" -gt 0 ]; then
  echo ""
  echo "Report this full output back for root-cause fixes."
  exit 1
fi
exit 0

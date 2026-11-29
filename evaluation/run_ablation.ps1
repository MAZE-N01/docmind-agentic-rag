# Runs the benchmark with one improvement added at a time.
# Every model is set explicitly so your .env file cannot change the comparison.
# Usage (from the project root):
#   .\evaluation\run_ablation.ps1            # all 4 runs
#   .\evaluation\run_ablation.ps1 -Only 1    # just run 1 (use this when your daily API limit is tight)
param([int[]]$Only = @(1, 2, 3, 4))
$small = "openai/gpt-oss-20b"
$big   = "openai/gpt-oss-120b"
$e5    = "intfloat/multilingual-e5-small"
$runs = @(
  @{ label = "1) baseline: MiniLM embeddings, no reranker, small answer model"; embed = "sentence-transformers/all-MiniLM-L6-v2"; rerank = "0"; answer = $small },
  @{ label = "2) + multilingual-e5 embeddings";                                embed = $e5; rerank = "0"; answer = $small },
  @{ label = "3) + cross-encoder reranker";                                    embed = $e5; rerank = "1"; answer = $small },
  @{ label = "4) + stronger answer model (gpt-oss-120b)";                      embed = $e5; rerank = "1"; answer = $big }
)
$i = 0
foreach ($r in $runs) {
    $i++
    if ($Only -notcontains $i) { continue }
    Write-Host "`n=== $($r.label) ===" -ForegroundColor Cyan
    $env:LLM_MODEL = $small; $env:EMBED_MODEL = $r.embed; $env:RERANK = $r.rerank
    $env:ANSWER_MODEL = $r.answer; $env:ARABIC_MODEL = $r.answer
    $env:MODEL_FALLBACK = "0"   # a rate limit should stop the run, not silently switch models
    python -m evaluation.evaluate --k 4
}
Remove-Item Env:LLM_MODEL, Env:EMBED_MODEL, Env:RERANK, Env:ANSWER_MODEL, Env:ARABIC_MODEL, Env:MODEL_FALLBACK -ErrorAction SilentlyContinue
Write-Host "`nDone. Compare the runs with:  mlflow ui" -ForegroundColor Green

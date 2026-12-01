# Retrieval-only ablation. It never calls the answer LLM, so it uses almost no API quota.
# It runs on a clean copy of the paper (data/eval_docs) so your own library cannot change the numbers.
#   .\evaluation\run_retrieval_ablation.ps1
$ErrorActionPreference = "Stop"

$paper = Get-ChildItem data/docs -Filter "1706.03762*.pdf" | Select-Object -First 1
if (-not $paper) { throw "Put the Attention Is All You Need PDF (1706.03762*.pdf) in data/docs first." }
New-Item -ItemType Directory -Force data/eval_docs | Out-Null
Copy-Item $paper.FullName data/eval_docs -Force

$env:DOCS_DIR = "data/eval_docs"
$env:CHROMA_DIR = "chroma_eval"

$runs = @(
    @{ Name = "1) MiniLM, dense only";             Embed = "sentence-transformers/all-MiniLM-L6-v2"; Hybrid = "0"; Rerank = "0" },
    @{ Name = "2) multilingual-e5, dense only";    Embed = "intfloat/multilingual-e5-small";         Hybrid = "0"; Rerank = "0" },
    @{ Name = "3) multilingual-e5 + BM25";         Embed = "intfloat/multilingual-e5-small";         Hybrid = "1"; Rerank = "0" },
    @{ Name = "4) multilingual-e5 + BM25 + rerank"; Embed = "intfloat/multilingual-e5-small";        Hybrid = "1"; Rerank = "1" }
)
foreach ($r in $runs) {
    Write-Host "`n=== $($r.Name) ==="
    $env:EMBED_MODEL = $r.Embed
    $env:HYBRID = $r.Hybrid
    $env:RERANK = $r.Rerank
    python -m evaluation.evaluate --retrieval-only
}
Write-Host "`nDone. Reports are in evaluation/results/ and the runs are in MLflow (run: mlflow ui)."

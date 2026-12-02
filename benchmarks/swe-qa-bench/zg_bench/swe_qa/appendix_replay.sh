#!/usr/bin/env bash
set -euo pipefail

task="$1"
package="$2"
out="$3"
bench="$PWD/benchmarks/swe-qa-bench"
prefix="$RUNNER_TEMP/zg-appendix-replay"
binding="$(uv run --project "$bench" python -c 'from zg_bench.settings import ZVEC_GREP_BINDING_PACKAGE; print(ZVEC_GREP_BINDING_PACKAGE)')"
embedding="$(jq -er '.embedding_models.local' "$bench/ci-config.json")"
mkdir -p "$out"
npm install --prefix "$prefix" --omit=optional --no-audit --no-fund "$package" "$binding"
image="swe-qa-appendix-replay:$task"
docker build --tag "$image" "$bench/datasets/$task/environment"
docker run --rm --workdir /app \
  --volume "$prefix:/opt/zg-preflight:ro" \
  --volume "$(dirname "$(command -v node)"):/opt/zg-node:ro" \
  --volume "$bench/zg_bench/swe_qa:/opt/zg-replay:ro" \
  --volume "$out:/output" \
  "$image" bash -euc '
    export PATH="/opt/zg-node:/opt/zg-preflight/node_modules/.bin:$PATH"
    cp /opt/zg-replay/data/index.ignore .zg-bench-index.ignore
    printf ".zg-bench-index.ignore\n" >> .git/info/exclude
    zg --index --embedding "$2" --ignore-file .zg-bench-index.ignore --graph
    zg --status --check-ready
    node -e "
      const manifest = require(process.cwd() + \"/.zvec-grep/manifest.json\");
      const db = new (require(\"node:sqlite\").DatabaseSync)(\".zvec-grep/index/graph/graph.sqlite\", {readOnly: true});
      const edges = db.prepare(\"SELECT count(*) AS count FROM edges\").get().count;
      if (manifest.index.descriptor.graphIndexing !== true || edges === 0) process.exit(1);
      console.log(\"Verified ready graph, edges:\", edges);
    "
    export ZG_GRAPH_SEARCH_POLICY=pattern_two_track ZG_SELECTION_POLICY=complement ZG_GRAPH_ANCHOR_TAIL=1
    export ZG_SEARCH_SUPPLEMENTS_OFF=0 ZG_SEARCH_RELATED_OFF=1 ZG_SEARCH_APPENDIX_DIAGNOSTICS=off
    for arm in A B C; do
      zg --server off
      case "$arm" in
        A) export ZG_SEARCH_APPENDIX="" ;;
        B) export ZG_SEARCH_APPENDIX=graph ;;
        C) export ZG_SEARCH_APPENDIX=pool ;;
      esac
      export ZG_BENCH_GRAPH_TRACE_FILE="/output/$arm-trace.jsonl"
      : > "$ZG_BENCH_GRAPH_TRACE_FILE"
      zg --server on
      zg --server status --check-ready
      node /opt/zg-replay/appendix_replay.mjs "$1" "$arm" /output
    done
    node /opt/zg-replay/appendix_replay.mjs "$1" compare /output
  ' bash "$task" "$embedding"

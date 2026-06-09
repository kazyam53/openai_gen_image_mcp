# openai-gen-image-mcp

OpenAI の `gpt-image-2` を使った画像生成 MCP サーバです。Claude Code / Codex から
テキスト指示（および任意で参考画像）を与えて画像を生成・編集できます。

## 機能

- `generate_image`: テキスト指示から画像を生成（`gpt-image-2` / `gpt-image-1`）
- `edit_image`: 1 枚以上の入力画像 + テキスト指示から画像を編集・合成（マスクオプションあり）
- `size` / `quality` / `background` / `output_format` / `n` を指定可能
- 生成画像は指定パスまたは OS の一時ディレクトリに保存。MCP `Image` コンテンツブロック
  として返すため、対応クライアント（Claude Code 等）ではインラインで表示される
- 保存先の絶対パスも併せて返すため、Codex / スクリプトから後続処理につなげやすい
- 対応フォーマット (入力画像): `.png`, `.jpg`, `.jpeg`, `.webp`（各 25MB 以下）

## インストール

以下のセットアップ手順は [Claude Code](https://docs.anthropic.com/en/docs/claude-code) 向けです。
他の MCP クライアント（Codex など）の設定例は [Codex で使う](#codex-で使う) を参照してください。

### 前提

- Python 3.12 以上
- [uv](https://docs.astral.sh/uv/) がインストール済み
- OpenAI API キー（`sk-...` で始まる文字列）を.bashrcなどに環境変数として設定すること

### Git URL から直接インストール（推奨）

クローン不要で、GitHub URL を指定するだけでインストールできます。

```bash
claude mcp add openai-gen-image \
  -e OPENAI_API_KEY=sk-your-api-key-here \
  -- uvx --from git+https://github.com/kazyam53/openai_gen_image_mcp.git openai-gen-image-mcp
```

ユーザースコープ（全プロジェクト共通）で登録する場合は `-s user` を追加してください。

```bash
claude mcp add openai-gen-image -s user \
  -e OPENAI_API_KEY=sk-your-api-key-here \
  -- uvx --from git+https://github.com/kazyam53/openai_gen_image_mcp.git openai-gen-image-mcp
```

登録後、`claude mcp list` で `openai-gen-image: ... - ✓ Connected` が確認できれば完了です。

### ローカルクローンからインストール

ローカルでの開発・カスタマイズ用:

```bash
git clone https://github.com/kazyam53/openai_gen_image_mcp.git
cd openai_gen_image_mcp
uv sync
claude mcp add openai-gen-image \
  -e OPENAI_API_KEY='${OPENAI_API_KEY}' \
  -- uv run --directory "$(pwd)" openai-gen-image-mcp
```

### Claude Code の `settings.json` で設定する場合

`~/.claude/settings.json` に以下を追加:

```json
{
  "mcpServers": {
    "openai-gen-image": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/kazyam53/openai_gen_image_mcp.git",
        "openai-gen-image-mcp"
      ],
      "env": {
        "OPENAI_API_KEY": "${OPENAI_API_KEY}"
      }
    }
  }
}
```

### Codex で使う

`~/.codex/config.toml` に以下を追加:

```toml
[mcp_servers.openai-gen-image]
command = "uvx"
args = [
  "--from",
  "git+https://github.com/kazyam53/openai_gen_image_mcp.git",
  "openai-gen-image-mcp",
]
env = { OPENAI_API_KEY = "${OPENAI_API_KEY}" }
```

### Codex 経由で画像生成する

OpenAI API を直接呼ばず、Codex CLI のログイン済みセッションから built-in `image_gen`
を使わせる場合は、`OPENAI_GEN_IMAGE_BACKEND=codex` を指定します。このモードでは
`OPENAI_API_KEY` は不要です。

```toml
[mcp_servers.openai-gen-image]
command = "uv"
args = [
  "run",
  "--directory",
  "/home/toyota/openai_gen_image_mcp",
  "openai-gen-image-mcp",
]
env = { OPENAI_GEN_IMAGE_BACKEND = "codex" }
```

Git URL から起動する場合:

```toml
[mcp_servers.openai-gen-image]
command = "uvx"
args = [
  "--from",
  "git+https://github.com/kazyam53/openai_gen_image_mcp.git",
  "openai-gen-image-mcp",
]
env = { OPENAI_GEN_IMAGE_BACKEND = "codex" }
```

Codex バックエンドは内部で `codex exec` を起動し、指定された `output_path` に画像を保存するよう
Codex に依頼します。Codex CLI 側で built-in `image_gen` が利用できない環境では失敗します。
また、MCP サーバ自身や OpenAI Images API を呼ばないようにプロンプトで明示して、再帰呼び出しを
避けています。

## 環境変数

| 変数名 | 必須 | 説明 |
|--------|------|------|
| `OPENAI_GEN_IMAGE_BACKEND` | 任意 | `"openai"`（デフォルト）または `"codex"`。`"codex"` の場合は Codex CLI 経由で生成 |
| `OPENAI_API_KEY` | `openai` バックエンドのみ必須 | OpenAI API キー（`sk-...` で始まる文字列） |
| `OPENAI_GEN_IMAGE_CODEX_COMMAND` | 任意 | Codex バックエンドで起動するコマンド。デフォルトは `codex` |
| `OPENAI_GEN_IMAGE_CODEX_MODEL` | 任意 | Codex バックエンドの `codex exec --model` に渡すモデル名 |
| `OPENAI_GEN_IMAGE_CODEX_TIMEOUT_SECONDS` | 任意 | Codex バックエンドのタイムアウト秒数。デフォルトは `900` |

`claude mcp add` コマンドの `-e KEY=VALUE` で渡すのが簡単です。ローカル開発時は
`.env` ファイルに記載することもできます（`.env.example` を参照）。

## MCP ツール

### `generate_image`

テキストから画像を生成します。

| パラメータ | 型 | デフォルト | 説明 |
|-----------|----|----------|------|
| `prompt` | string | — | 必須。画像生成の指示（英語推奨、詳細な描写ほど効果的、最大 32000 文字） |
| `size` | string | `"auto"` | `"1024x1024"`, `"1536x1024"`, `"1024x1536"`, `"2048x2048"`, `"auto"` |
| `quality` | string | `"high"` | `"low"`, `"medium"`, `"high"`, `"auto"` |
| `background` | string | `"auto"` | `"opaque"`, `"transparent"`, `"auto"`（`transparent` は `output_format` が `png` / `webp` のときのみ指定可。`jpeg` 併用時は `ValueError` で拒否） |
| `output_format` | string | `"png"` | `"png"`, `"jpeg"`, `"webp"` |
| `n` | int | `1` | 生成枚数（1〜10） |
| `output_path` | string \| null | `null` | 保存先の絶対パス。省略時は OS の一時ディレクトリ（Linux では通常 `/tmp/openai_gen_image_*`）に保存。既存ファイルは上書きされる |
| `model` | string | `"gpt-image-2"` | 使用モデル |

**戻り値:**
- `Image` コンテンツブロック × `n` 枚（対応クライアントでインライン表示）
- 保存先パス一覧を含む `TextContent` 1 件（Codex / スクリプトでのパス取得用）

**拡張子の扱い:**
- `n=1` のときは `output_path` のパスをそのまま使用（拡張子を置き換えない）
- `n>1` のときは `{stem}_{i}` の連番に `output_format` 対応の拡張子（`.png` / `.jpg` / `.webp`）を付ける

### `edit_image`

入力画像とテキスト指示から画像を編集・合成します。インペインティング、参照画像を
使ったバリエーション生成、複数画像の合成などが可能です。

| パラメータ | 型 | デフォルト | 説明 |
|-----------|----|----------|------|
| `prompt` | string | — | 必須。編集指示（最大 32000 文字） |
| `image_paths` | list[string] | — | 必須。入力画像の絶対パス配列（各 25MB 以下、複数指定可、`.png`/`.jpg`/`.jpeg`/`.webp`） |
| `size` | string | `"auto"` | `"1024x1024"`, `"1536x1024"`, `"1024x1536"`, `"auto"`（`2048x2048` は **非対応**） |
| `quality` | string | `"high"` | `generate_image` と同じ |
| `background` | string | `"auto"` | `generate_image` と同じ |
| `output_format` | string | `"png"` | `generate_image` と同じ |
| `n` | int | `1` | 1〜10 |
| `output_path` | string \| null | `null` | `generate_image` と同じ |
| `mask_path` | string \| null | `null` | マスク画像の絶対パス。透明領域のみが編集対象（インペインティング） |
| `model` | string | `"gpt-image-2"` | `generate_image` と同じ |

## 使用例

Claude Code 上での自然言語呼び出し例:

```
generate_image で "a minimalist illustration of a mountain landscape at sunrise,
flat design, vivid colors" を size=1536x1024 quality=high で生成して
```

```
edit_image で /tmp/logo.png を参考にして背景を透明にして。
output_path=/tmp/logo_transparent.png background=transparent
```

## トラブルシューティング

| 症状 | 対処 |
|------|------|
| `OPENAI_API_KEYが設定されていません` | `claude mcp add` の `-e OPENAI_API_KEY=...` で渡すか、`.env` に `OPENAI_API_KEY=sk-...` を記載 |
| `OpenAIがリクエストを拒否しました` | プロンプトに不適切な表現がないか確認。モデル側のモデレーションによる拒否の可能性 |
| `OpenAIレート制限に達しました` | 時間をおいて再試行。課金プランのレート上限を確認 |
| `画像サイズが上限を超えています` | 入力画像を 25MB 未満に圧縮 |
| `未対応の画像形式です` | 入力画像は `.png`, `.jpg`, `.jpeg`, `.webp` のいずれかに変換 |
| Claude Code 上で `✗ Failed to connect` | `uvx` が `$PATH` にあるか確認、`uv --version` で動作確認 |
| `claude mcp list` に出ない | スコープを間違えていないか確認（`-s user` / `-s project` / `-s local`） |

## 一時ディレクトリについて

`output_path` を指定しないと、Python の `tempfile.mkdtemp` が選ぶ OS の一時ディレクトリ
（Linux では通常 `/tmp/openai_gen_image_*`、macOS では `$TMPDIR` 配下の
`/var/folders/.../openai_gen_image_*`、Windows では `%TEMP%` 配下）に自動保存されます。
このディレクトリは **自動で削除されません**。長期セッションで大量に生成する場合は、
明示的に `output_path` を指定するか、OS の一時ディレクトリ自動クリーンアップに委ねてください。

## セキュリティ

- OpenAI が `url` を含むレスポンスを返した場合、HTTPS スキームのみ許可して
  ダウンロードします（SSRF 緩和）。`http` ほか非 HTTPS は `RuntimeError` で拒否。
- ダウンロードには 60 秒のタイムアウトを設定しています。

## 開発

```bash
# 依存インストール
uv sync

# テスト
uv run pytest -v

# フォーマットとリント
uv run ruff format .
uv run ruff check . --fix --unsafe-fixes

# サーバ起動 (ローカル確認)
OPENAI_API_KEY=sk-... uv run openai-gen-image-mcp
```

# Embedded tokenizer vocabularies

These gzip files contain the unmodified OpenAI BPE rank data from
`https://openaipublic.blob.core.windows.net/encodings/<encoding>.tiktoken`.
They let Reliquary construct every supported tokenizer without HTTP requests,
filesystem caches, or changes to the upstream library's global loader.
`p50k_edit` shares the `p50k_base` vocabulary.

The SHA-256 digests below match the pinned OpenAI tiktoken 0.8.0 definitions at
https://github.com/openai/tiktoken/blob/0.8.0/tiktoken_ext/openai_public.py.
They cover the decompressed bytes. Tests verify these digests.

| Encoding | SHA-256 |
| --- | --- |
| r50k_base | 306cd27f03c1a714eca7108e03d66b7dc042abe8c258b44c199a7ed9838dd930 |
| p50k_base | 94b5ca7dff4d00767bc256fdd1b27e5b17361d7b8a5f968547f9f23eb70d2069 |
| cl100k_base | 223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7 |
| o200k_base | 446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d |

The two numbered o200k_base files split the vocabulary before rank 100000.
Each file is a complete gzip member under 1 MiB. Reading them in numeric order
reconstructs the upstream vocabulary. Compression uses gzip with an mtime of zero. `LICENSE.openai` preserves the
OpenAI tiktoken MIT notice. The encoding definitions in `../token_local.go`
are adapted from pkoukk/tiktoken-go v0.1.8 under `LICENSE.pkoukk`.

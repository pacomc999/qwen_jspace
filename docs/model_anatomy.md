# Inside Qwen3.5-4B: what the layers are

A guide to the parts of the model we play with, using **real numbers measured on our
own copy** (Qwen3.5-4B, Q4_K_M, 2026-12-10). Every measurement can be repeated in
`notebooks/anatomy.ipynb`.

## 1. The big picture

A language model does one thing: given some text, give a score to every possible next
token. Writing a whole answer is that step in a loop: pick the best token, add it to the
text, run again.

```
 "A spider has"
       |
       v   1. split into tokens          ["A", " spider", " has"]
       v   2. look up each token          3 lists of 2560 numbers   (embedding table)
       v   3. 32 layers update the lists  each layer adds a little   (the residual stream)
       v   4. final norm + word table     248,320 scores for the next token
       v   5. pick the best               " eight"
       |
       +---> add " eight" to the text, go back to 1 (only the new token is computed)
```

Steps 2 and 4 use the **same table** (the model is "tied"): the list of numbers that
means "spider" on the way in is also the pattern that makes the model say "spider" on the
way out.

## 2. Tokens

The model never sees letters, only **tokens**: pieces of text from a fixed list of
**248,320**. Common words are one token, rare words are split:

| Text | Tokens |
|---|---|
| `" spider"` | `" spider"` (one token, **with its leading space**) |
| `" tarantula"` | `" tar"`, `"ant"`, `"ula"` |
| `"The Eiffel Tower"` | `"The"`, `" Eiff"`, `"el"`, `" Tower"` |

This is why our swaps need single-token words with the space: `" spider"` and `"spider"`
are different tokens.

## 3. The embedding table: meaning as directions

Each token has one row in a table: **2560 numbers**. Think of it as an arrow in a
2560-dimensional space. Training arranges the arrows so that **related words point in
similar directions**. Measured on our model (similarity 1 = same direction, 0 = unrelated):

| Word | Closest rows in the table |
|---|---|
| `" spider"` | `" Spider"` 0.68, `" spiders"` 0.64, `"蜘蛛"` (Chinese) 0.60, `" snake"` 0.30 |
| `" Paris"` | `"Paris"` 0.76, `"巴黎"` (Chinese) 0.60, `" PARIS"` 0.48, `" London"` 0.47 |

Note: Chinese "spider" sits next to English "spider". Meaning, not spelling, decides
the direction. The whole J-space idea builds on this: **concepts are directions**.

## 4. The residual stream: a whiteboard per token

Each token carries its 2560 numbers through the model. This list is called the
**residual stream**. Picture a **whiteboard** for each token: every layer reads the
board, works something out, and **adds** its result to the board. Nothing is erased;
layers only add.

```
h = embedding of the token                     (the board starts with the word itself)
for each of the 32 layers:
    h = h + Attention( norm(h) )               (bring in information from other tokens)
    h = h + MLP( norm(h) )                     (think about it, recall facts)
```

`norm` (RMSNorm) just rescales the board to a standard size before a part reads it, so
each part sees comfortable numbers.

Measured: following the token `" to"` in *"Fact: A spider has a number of legs equal
to"*, the board starts with size 0.7 and ends with size **76**: it grows about 100 times,
because 32 layers keep adding. Each layer adds about **20 to 60%** of what is already
there. The lens and our edits work on this board, between the layers.

## 5. Inside one layer

Every layer has the same two halves. Only the first half comes in two kinds.

### 5a. Attention: moving information between tokens

The only place where tokens talk to each other. The token `" to"` has to know the
sentence was about a spider's legs; attention lets it **look back at earlier tokens and
copy what it needs** onto its own board.

Qwen3.5 uses two kinds, in a fixed pattern of 3 + 1:

```
layer:  0  1  2  3  4  5  6  7  8 ...  28 29 30 31
kind:   L  L  L  F  L  L  L  F  L ...   L  L  L  F      L = linear (24 layers), F = full (8 layers)
```

| | Full attention (8 layers: 3, 7, 11, ..., 31) | Linear attention (24 layers) |
|---|---|---|
| How it looks back | compares the token with **every** earlier token and takes a weighted mix | keeps a **running memory** (a small notepad per head) updated after every token |
| Analogy | rereading the whole page each time | keeping notes while reading |
| Cost for long texts | grows with the text length | constant per token |
| Details | 16 heads asking questions, 4 shared heads answering, 256 numbers per head | "Gated DeltaNet": 32 heads, each with a 128 x 128 memory that can forget |

A **head** is one independent "question" a token can ask, e.g. "which earlier word was
the subject?". Many heads run side by side, each adding its findings to the board.

### 5b. The MLP: thinking and remembering

The second half works on **each token alone** (no looking around). It widens the board
from 2560 to **9216** numbers, applies a switch-like function (SwiGLU) that turns parts on
or off, and shrinks back to 2560. Research suggests much of a model's **factual knowledge
lives here**: "spider + number of legs" recalls "eight".

### Where the 4.2 billion parameters are (counted from our model file)

| Part | Parameters | Share |
|---|---|---|
| MLPs (32 layers x 70.8 M) | 2.27 B | 54% |
| Linear attention (24 layers) | 1.01 B | 24% |
| Embedding / word table (shared) | 0.64 B | 15% |
| Full attention (8 layers) | 0.29 B | 7% |
| Norms | a few thousand | ~0% |

Compressed to about 4.5 bits per parameter, this is the 2.7 GB file on the laptop.

## 6. The end: from numbers to a word

After layer 31 the board is normalised once more and compared with **every row of the
word table** (a dot product: how much does the board point in that word's direction?).
That gives 248,320 scores. The highest wins (our scripts always take the top one,
"greedy"). For the spider question it is `" eight"`.

## 7. Following one token through the layers (measured)

The token `" to"` at the end of *"Fact: A spider has a number of legs equal to"*.
**size** = size of its board; **attention** and **MLP** = how much each half added,
relative to the board; **J-lens** = what the lens reads on the board.

| Layer | Kind | Size | Attention | MLP | J-lens top word |
|---|---|---|---|---|---|
| 0 | linear | 2.3 | 320% | 34% | (punctuation) |
| 3 | full | 4.0 | 86% | 42% | `" ..."` |
| 7 | full | 7.1 | 61% | 58% | `" ..."` |
| 11 | full | 9.1 | 40% | 50% | `" ..."` |
| 15 | full | 10.3 | 24% | 32% | `"____"` |
| 19 | full | 15.2 | 41% | 40% | `"\n"` |
| 21 | linear | 18.6 | 22% | 33% | `" number"` |
| 23 | full | 25.3 | 30% | 53% | `" spiders"` |
| 27 | full | 34.5 | 28% | 38% | `" twice"` |
| 29 | linear | 47.1 | 20% | 37% | `" eight"` |
| 31 | full | 76.4 | 35% | 96% | (final layer: says `" eight"`) |

What to notice:
- **Early layers** (0 to 10): the lens sees punctuation and `"..."`: the model is working
  out grammar and "a gap to fill comes next".
- **Middle layers** (11 to 20): `"____"`, a blank. The model knows *a number goes here*
  but has not settled on it.
- **Late middle** (21 to 28): the facts appear: `number`, `spiders`, `twice`. This is the
  J-space at work.
- **Last layers** (29 to 31): the answer `eight`. The board grows fastest here, and the
  last MLP adds almost as much as the whole board (96%): it is writing the final answer.

## 8. Where the lens and our edits fit in

**Logit lens (the naive way).** Take a middle board and apply the final step (section
6) to it directly. It fails in the middle (we see noise) because middle boards are
written in a different "language" than the last layer expects.

**Jacobian lens.** For each layer, measure how the final board would react to a small
nudge on this layer's board, averaged over many texts. That reaction is a matrix `J`
(2560 x 2560): a **translator** from layer l's language into the last layer's language.
`J h` then reads cleanly. Fitting `J` is what the backward passes compute: one
backward pass measures the reaction for a few output numbers at once.

**Concept directions.** Running the translator backwards gives, for each word and layer,
the direction on the board that the lens reads as that word.

**Swap and steer** simply **edit the board between two layers**: measure how much of
"spider" and "ant" is on it and trade them (swap), or add some "ocean" (steer). The
following layers read the edited board as if it had always been like that.

## 9. How Qwen 4 differs (for later)

| | Qwen3.5-4B | Qwen4-35B-A3B |
|---|---|---|
| Layers | 32 | 40 |
| Board size | 2560 | 2048, but **4 boards side by side** ("hyper-connections"), mixed at the end |
| MLP | one per layer | **256 small MLPs ("experts") per layer, a router picks 8 per token**, plus one shared by all (so only 3 B of 35 B parameters work per token) |
| Extra | | huge n-gram tables (20 B parameters) looked up from the last few tokens |

## Glossary

| Word | Meaning |
|---|---|
| token | a piece of text from the model's fixed list of 248,320 |
| embedding | the 2560 numbers a token starts with (its row of the word table) |
| residual stream / board | the 2560 numbers a token carries through the layers |
| layer | one step: attention (look at other tokens) + MLP (think about this token) |
| head | one independent "question" inside attention |
| norm (RMSNorm) | rescale the numbers to a standard size |
| logits / scores | the 248,320 numbers at the end, one per possible next token |
| parameter | one learned number in the model (4.2 billion here) |
| J (Jacobian) | how the final board reacts to a nudge on a middle board; the lens |

# Arkitektur och läranteckningar

## 1. Arkitekturen på en minut

```text
TinyShakespeare.txt
  → räkna tecken och bygg vokabulär
  → koda texten och skriv train/validation som .npy
  → bygg X och Y i batchar från train-filen
  → slå upp och addera token- och positionsvektorer för X
  → [B, T, C] med embeddings, som sedan kastas
```

| Fil | Ansvar |
| --- | --- |
| [main.py](src/main.py) | Väljer TinyShakespeare, kör förbehandlingen och anropar `Model.embed()` för varje train-batch. |
| [tokenizer.py](src/tokenizer.py) | Samlar tecken, bygger vokabulären och översätter mellan text och token-ID:n. |
| [data_loader.py](src/data_loader.py) | Läser text i block, skriver de två delmängderna och bygger batchar med nästa tecken som facit. |
| [model.py](src/model.py) | Skapar embeddingtabellerna och adderar deras uppslagna vektorer. Här finns även stubbar för attention och träning. |
| [config.py](src/config.py) | Samlar standardvärden för förbehandling, batchar och modellens dimensioner. |

## 2. Så fungerar det som redan är byggt

### Från tecken till sparade token-ID:n

`main.py` läser UTF-8-texten i block om högst 10 000 tecken. Första passet räknar tecknen och samlar alla unika tecken, inklusive blanksteg och radbrytningar. `build_vocab()` sorterar dem och numrerar dem från 0. `stoi` slår upp ett teckens ID och `itos` översätter tillbaka. Varje tecken ger ett ID.

I andra passet kodar `preprocess()` hela texten med samma vokabulär. De första 90 procenten av tecknen (avrundat nedåt) blir train och resten blir validation, i källans ordning. Resultatet hamnar i `data/processed/` som `TinyShakespeare_train.npy` och `TinyShakespeare_val.npy`. Train är underlaget för framtida viktuppdateringar och validation är till för att mäta hur modellen fungerar på den undanhållna delen. I dag läser `main.py` bara train-batcharna efter att båda filerna skrivits.

`.npy` lagrar varje del som en endimensionell NumPy-array av `np.int64`. `open_memmap()` låter förbehandlingen fylla filerna blockvis. När `iter_batches()` öppnar en fil med `mmap_mode="r"` hämtar operativsystemet filsidor vid behov och koden kopierar den aktuella batchen till CPU-tensorer. Hela arrayen behöver därför aldrig läsas in på en gång. Återanvändning mellan körningar kräver samma vokabulär. `main.py` sparar ingen vokabulär och skriver över båda `.npy`-filerna vid varje körning. Det sker även vid import eftersom skriptet saknar en `__main__`-guard.

### X, Y, stride och batchar

Tänk dig texten `ABCDEF`, sekvenslängd 3, stride 2 och batch size 2. Tabellen visar tecknen för läsbarhet. Koden använder deras heltals-ID:n.

| Startindex | X (indata) | Y (facit) |
| --- | --- | --- |
| 0 | A B C | B C D |
| 2 | C D E | D E F |

Sekvenslängden ger tre kolumner per rad. Stride flyttar nästa rads start två steg i texten. Batch size samlar upp till två rader i samma batch. I varje kolumn är Y tecknet direkt efter X i källtexten. Därför behövs fyra källtecken för att skapa ett exempel med tre kolumner.

I repot är `SEQUENCE_LENGTH = 128`, `SEQUENCE_STRIDE = 128` och `BATCH_SIZE = 64`. Både X och Y har formen `[B, T]`, där B är antal sekvenser (upp till 64) och T är antal positioner per sekvens (128). `embed(X)` ger `[B, T, C]`, där C är `EMBEDDING_DIM = 32`, alltså 32 värden per position. En full batch går från `[64, 128]` till `[64, 128, 32]`. Sista batchen kan ha färre rader.

### Två uppslag, en summa

`Model.__init__()` skapar `token_embedding_layer` med en rad per token-ID och `position_embedding_layers` med en rad per position (128 som standard). ID:t väljer en rad i den första tabellen. Positionen inom sekvensen väljer en rad i den andra. Positionerna börjar om på 0 för varje sekvens.

Med två värden per rad som räkneexempel kan token-ID 0 välja teckenvektorn `[1.0, 2.0]` och position 1 välja positionsvektorn `[0.5, -1.0]`. `embed()` adderar dem elementvis till `[1.5, 1.0]`. ID:t är heltalsindexet. De två tabellraderna innehåller träningsbara vikter. Summan är det beräknade resultatet för just det tecknet på den positionen.

När träning finns kommer en prediktionsdel att ge logits för nästa token, och en loss som cross-entropy mäter felet mot Y. Backpropagation räknar ut hur varje använd vikt påverkar loss. Eftersom `embed()` adderar vektorerna går gradienten från summan tillbaka till båda tabellraderna. Med enkel gradientnedstigning drar optimeraren bort gradienten multiplicerad med inlärningstakten. En positiv gradient sänker vikten eftersom en höjning lokalt skulle höja loss. En negativ gradient höjer vikten. I dag beräknar `main.py` bara embeddings, lämnar Y oanvänt och gör inga viktuppdateringar.

## 3. Var jag slutade och vad jag gör härnäst

- **Implementerat** är teckenvokabulär, förbehandling, X/Y-batchar och summan av token- och positions-embeddings.
- **Stubbar** är `Model.self_attention()`, som skapar lokala Q/K/V-lager från 32 till `HEAD_DIM = 16` utan att använda dem, samt `Model.train()`, som innehåller `pass`. [generate.py](src/generate.py) innehåller en plan för textgenerering.
- **Kvar** är attention-beräkningen, ett prediktionslager som ger logits för vokabulären, loss, optimerare, tränings- och valideringsloop samt textgenerering. `Model` saknar också `torch.nn.Module` som basklass, så modellens parametrar är ännu inte automatiskt registrerade på modellnivå.

I self-attention projiceras samma embedding till **Q** (query, vad positionen söker), **K** (key, vad varje position matchar mot) och **V** (value, vad positionen bidrar med). Jämför varje query med varje key för att få poäng. Den kausala masken spärrar framtida positioner före softmax, så att modellen bara kan väga ihop values från den egna och tidigare positioner. Första steget är att spara projektionslagren på modellen och använda dem på en batch. [GitHub-issue #5 om self-attention](https://github.com/jungwonenjoyericl/small-language-model/issues/5)

### Första testet vid omstart

Kör från repots rot med beroendena installerade. Samma ID på två positioner ska få samma teckenvektor, men olika summor när positionsvektorerna skiljer sig.

```bash
PYTHONPATH=src python - <<'PY'
import torch
from model import Model

model = Model(vocab_size=1, sequence_length=2, embedding_dim=2)
with torch.no_grad():
    model.token_embedding_layer.weight.copy_(torch.tensor([[1.0, 2.0]]))
    model.position_embedding_layers.weight.copy_(torch.tensor([[0.0, 0.0], [0.5, -1.0]]))

result = model.embed(torch.tensor([[0, 0]]))
assert result.shape == (1, 2, 2)
torch.testing.assert_close(result, torch.tensor([[[1.0, 2.0], [1.5, 1.0]]]))
PY
```

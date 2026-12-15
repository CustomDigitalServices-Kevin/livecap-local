# LiveCap Local

Comment fonctionne l'outil : [article en français](https://www.custom-digital-services.com/blog/livecap-sous-titres-traduction-reunion-local/?utm_source=github&utm_medium=readme&utm_campaign=livecap-local) · How it works: [English article](https://www.custom-digital-services.com/en-us/blog/livecap-sous-titres-traduction-reunion-local/?utm_source=github&utm_medium=readme&utm_campaign=livecap-local)

LiveCap sous-titre et traduit les réunions Teams entre le français et l'anglais.
La capture, la transcription Kyutai et la traduction Ollama s'exécutent sur
cet ordinateur. Le premier téléchargement des modèles nécessite Internet.

LiveCap captions and translates Teams meetings between French and English.
Audio capture, Kyutai transcription and Ollama translation run on this computer.
The initial model downloads require internet access.

Voir `CONTRACT.md` pour les interfaces entre modules, et le PRD
(`.taskmaster/docs/prd.txt`) pour le perimetre complet.

## Prerequis

- Windows, GPU NVIDIA compatible CUDA 12.8 (valide sur RTX 5080, Blackwell sm_120)
- Python 3.12
- [uv](https://docs.astral.sh/uv/) installe (`pip install uv` ou standalone)
- Pour la traduction, installer [Ollama](https://ollama.com) et télécharger
  le modèle avec `ollama pull qwen3:4b-instruct`. Si Ollama reste indisponible
  après la tentative de démarrage, LiveCap affiche « Transcription seule »
  et conserve les phrases originales. Il réessaie automatiquement à la
  prochaine phrase à traduire.

For translation, install Ollama and run `ollama pull qwen3:4b-instruct`.
If Ollama remains unavailable, LiveCap displays “Transcription only” and
keeps the original captions. It automatically retries on the next sentence
that needs translation.

## Installation

Le venv se cree avec `uv`. Torch doit venir de l'index PyTorch cu128 (l'index
PyPI par defaut ne fournit pas les wheels CUDA) :

```bash
uv venv --python 3.12 .venv

# 1. Torch cu128
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 torch

# 2. Le reste des dependances, depuis PyPI
uv pip install --python .venv moshi soundfile PyAudioWPatch PyQt6 pyyaml pytest pytest-qt

# 3. PIEGE CONFIRME : l'etape 2 (moshi) redescend torch vers un build CPU
#    (2.9.1) depuis PyPI par defaut, car moshi ne contraint pas l'index.
#    Reinstaller torch cu128 en DERNIER pour ecraser ce downgrade :
uv pip install --python .venv --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128"
```

Versions validées le 18 juillet 2026 et à l'installation de ce projet
`torch==2.11.0+cu128` et `moshi==0.2.13`.

`uv pip check` signale une incompatibilite `moshi requires torch<2.10` : c'est
un plafond de metadonnees de moshi trop strict, sans impact fonctionnel — le
POC a valide `torch 2.11.0+cu128` + `moshi 0.2.13` en conditions reelles
(RTX 5080, transcript EN/FR correct). Le meme warning est present dans le venv
du POC. A surveiller si moshi publie une nouvelle version, sinon ignorer.

### Verification post-install

```bash
.venv/Scripts/python.exe -c "import torch; assert torch.cuda.is_available()"
.venv/Scripts/python.exe -c "import moshi, PyQt6, pyaudiowpatch, yaml"
uv pip check --python .venv
```

## Modèles et réseau / Models and network

Au premier lancement, Moshi télécharge `kyutai/stt-1b-en_fr` depuis Hugging Face.
Un cache incomplet peut nécessiter un nouveau téléchargement. Quand tous les
fichiers du modèle sont présents, LiveCap active `HF_HUB_OFFLINE=1` et charge
directement les fichiers locaux, sans requête HEAD.

Par défaut, LiveCap contacte Ollama sur `127.0.0.1:11434`. Avant la capture, il refuse
les adresses distantes (y compris `OLLAMA_HOST`), les noms terminés par
`:cloud` ou `-cloud` et les modèles signalés par `remote_model` ou
`remote_host` dans `/api/tags`. Choisir un modèle local dans
`translation.model` et vérifier aussi `settings.local.yaml`, qui a priorité.

On first use, Moshi downloads `kyutai/stt-1b-en_fr` from Hugging Face.
An incomplete cache may require another download. With a complete cache,
LiveCap sets `HF_HUB_OFFLINE=1` and loads local files without a HEAD request.
By default, LiveCap uses Ollama on `127.0.0.1:11434`. Before capture, it rejects remote
addresses (including `OLLAMA_HOST`), model names ending in `:cloud` or `-cloud`,
and models with `remote_model` or `remote_host` in `/api/tags`. Select a
local `translation.model`. Values in `settings.local.yaml` take precedence.

## Configuration

Editer `config.yaml` a la racine du projet (schema documente dans
`CONTRACT.md`) :

- `target_lang` : `fr` ou `en` — langue vers laquelle traduire (la langue
  source est detectee implicitement par le modele ASR bilingue)
- `devices.loopback` / `devices.mic` : `auto`, un nom de peripherique, ou
  `none` pour `mic` (desactive la capture micro)
- `overlay.position`, `overlay.font_size`, `overlay.click_through`,
  `overlay.history` : apparence et comportement de l'overlay
- `log_transcript` : si `true`, ecrit le transcript horodate dans
  `transcripts/` (dossier ignore par git)

`livecap/config.py` valide ce fichier au demarrage et leve une erreur precise
si une cle est manquante ou invalide.

## Lancement

```bash
launch.cmd
```

`launch.cmd` définit `NO_TORCH_COMPILE=1` et transmet les arguments à
`.venv\Scripts\python.exe main.py`. Après avoir vérifié le fichier et les
paramètres, LiveCap essaie de démarrer Ollama si nécessaire. Si `OLLAMA_HOST`
indique `0.0.0.0` ou `[::]`, avec ou sans `http://` ou barre finale, LiveCap
contacte `127.0.0.1` sur le port indiqué ou sur `11434` par défaut.
LiveCap vérifie le modèle via `/api/tags` (2 secondes) avant la capture et
à chaque changement de modèle ou d'adresse. En direct, le panneau apparaît
une fois la capture audio démarrée. Le modèle se charge à la première
demande de traduction via `/api/chat` (5 secondes).

`launch.cmd` sets `NO_TORCH_COMPILE=1` and forwards arguments to
`.venv\Scripts\python.exe main.py`. After checking the file and settings,
LiveCap attempts to start Ollama if needed. If `OLLAMA_HOST` specifies
`0.0.0.0` or `[::]`, with or without `http://` or a trailing slash, LiveCap
connects to `127.0.0.1` on the specified port or `11434` by default.
LiveCap checks the model via `/api/tags` (2 seconds) before capture and
whenever the model or address changes. In live mode, the overlay appears
once audio capture has started. The first sentence that needs translation
triggers model loading via `/api/chat` (5 seconds).

Usage direct de `main.py` (`launch.cmd` transmet les memes arguments) :

```bash
# Mode normal : capture WASAPI (loopback + micro), overlay PyQt6
launch.cmd
launch.cmd --config config.yaml --device cuda

# Lire un WAV et garder la fenêtre ouverte pour relire les sous-titres.
# Process a WAV and keep the window open to review the captions.
launch.cmd --input-wav tests\fixtures\test_fr.wav

# --no-overlay : headless, exige --input-wav (pas de mode live sans overlay
# pour l'instant). Utilise par l'E2E scripte (tests/test_e2e.py).
launch.cmd --input-wav tests\fixtures\test_fr.wav --no-overlay
```

### Réglages / Settings

La roue dentée ou `Ctrl+Maj+F11` ouvre les réglages pendant la réunion.
Les changements sont enregistrés dans `settings.local.yaml`. Supprimer ce
fichier rétablit les valeurs de `config.yaml`. Changer de langue ou de modèle
efface le contexte, y compris pour les réponses encore en attente.
Modifier le nombre de tours conserve la réponse en cours.

Use the gear or `Ctrl+Shift+F11` to open settings during a meeting. Delete
`settings.local.yaml` to restore `config.yaml` defaults. Changing language or
model clears the context. Pending replies cannot restore the old context.
Changing the number of turns keeps the pending reply in context.

| Reglage | Effet |
|---------|-------|
| Modele | `qwen3:4b-instruct` (~126 ms) ou `qwen3:14b-q4_K_M` (~351 ms avec l'ASR charge) |
| Contexte | 0 a 5 phrases precedentes envoyees au modele |
| Traduire vers | francais ou anglais |
| Taille du texte / Text size | 10 à 96 px, plage étendue dans les deux sens pour les tailles héritées après conversion / 10 to 96 px, extended in either direction for inherited sizes after conversion |

Le panneau applique et enregistre la taille en pixels. Dans les deux fichiers
YAML, les valeurs sans unité ou avec `font_size_unit: pt` sont converties
depuis les points selon l'écran. À 96 PPP, les 22 points de la configuration
livrée donnent 29 px et un ancien réglage de 72 points donne 96 px.
Pour saisir directement des pixels, indiquer `font_size_unit: px` sous `overlay`.

The panel applies and saves sizes in pixels. In both YAML files, sizes with
no unit or with `font_size_unit: pt` are converted from points using the
display resolution. At 96 DPI, the default 22 points become 29 px and a
legacy 72-point setting becomes 96 px. To enter an exact pixel size, set
`font_size_unit: px` under `overlay`.

**Choix du modele.** Mesure du 2026-07-20 sur RTX 5080 (16,3 Go) : le 14B
traduit mieux les pronoms ("le lui transmettre" la ou le 4B produit du
flou), mais une fois le checkpoint Kyutai charge il ne tient plus
entierement en VRAM. Ollama rapporte alors 11%/89% CPU/GPU et la VRAM
atteint 15,3/16,3 Go. La latence reste sous le budget de 500 ms mais il n'y
a plus de marge pour un autre consommateur GPU. Le 4B reste le defaut.

**Contexte.** Les phrases precedentes sont rejouees comme de vrais tours de
dialogue. Mesure sur 5 cas : cela corrige la polysemie ("board summary" ->
"resume du conseil" au lieu de "du tableau") sur les deux modeles, et ne
change rien au reste. Ce n'est donc pas un gain general. Cout : environ
+70 tokens de prompt pour +1 a +10 ms.

### Raccourci Bureau / Desktop shortcut

Exécuter ce bloc PowerShell depuis la racine du projet. Après un déplacement
du projet, le réexécuter depuis son nouvel emplacement.

Run this PowerShell block from the project root. Repeat after moving the project.

```powershell
$root = (Get-Location).Path
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut((Join-Path ($ws.SpecialFolders('Desktop')) 'LiveCap Local.lnk'))
$s.TargetPath = Join-Path $root 'launch.cmd'
$s.WorkingDirectory = $root
$s.IconLocation = Join-Path $root 'assets\livecap.ico'
$s.WindowStyle = 7
$s.Save()
```

L'icone se regenere avec `.venv\Scripts\python.exe tools/make_icon.py`.

Garder la console ouverte pendant la session. Utiliser les commandes d'arrêt
ci-dessous pour enregistrer les dernières phrases avant de quitter.

Keep the console open. Use the controls below to save the last sentences
before exiting.

### Fin du traitement / Completion

Avec `--input-wav`, LiveCap vérifie le fichier, termine la reconnaissance,
traite dans l'ordre chaque phrase à traduire puis ferme le journal activé par
`log_transcript: true`. Seul le direct peut sauter des traductions pour
rattraper un retard. Sans interface, le bilan distingue les phrases transcrites,
traduites et conservées en version originale. Une erreur de lecture ou de
traitement donne un code de sortie non nul. Un WAV sans trame audio ou dont
les blocs annoncés dépassent la taille du fichier est refusé avant le démarrage,
y compris au format RF64. LiveCap refuse aussi les fichiers Wave64 plus courts
que la taille annoncée. Les WAV de taille provisoire produits sur la sortie
standard de FFmpeg ou d'eSpeak NG restent lisibles.
Avec interface, le journal se ferme en fin de fichier. Même après une pause,
la dernière phrase et les `history` phrases précédentes restent consultables
jusqu'à la fermeture de la fenêtre.

`Ctrl+C`, le bouton `X` ou `Ctrl+Alt+Q` interrompent le traitement. Si le
journal est activé, il conserve la traduction reçue pendant le délai d'arrêt
du traducteur et regroupe les autres phrases en attente en version originale.
LiveCap attend jusqu'à 3 secondes la fin de l'écriture et limite aussi l'attente
des périphériques audio. Seules les écritures terminées sont garanties.

With `--input-wav`, LiveCap validates the file, finishes recognition, processes
every eligible sentence in order and closes the transcript if enabled with
`log_transcript: true`. Only live capture may skip translations to catch up.
The headless summary counts transcribed, translated and original-only segments
separately. Read or processing failures return a nonzero exit code. A WAV
without audio frames or with chunks extending beyond the file is rejected
before startup, including RF64 files. LiveCap also rejects Wave64 files shorter
than their declared size. WAV files written to standard output by FFmpeg or
eSpeak NG with placeholder sizes remain readable. In windowed mode the log closes at
the end of the file.
Even after a pause, the latest caption and the previous `history` captions
remain available until you close the window.
Use `Ctrl+C`, `X` or `Ctrl+Alt+Q` to interrupt processing. If logging is enabled,
LiveCap logs a translation received during translator shutdown and writes
the remaining pending originals in one batch. It waits up to 3 seconds
for logging to finish and also limits the wait for audio devices. Only
completed writes are guaranteed.

### Controles de l'overlay

| Action | Geste / raccourci |
|--------|-------------------|
| Réglages / Settings | `Ctrl+Maj+F11` / `Ctrl+Shift+F11` |
| Deplacer le panneau | clic gauche + glisser (hors bouton `X` et poignee) |
| Redimensionner | glisser la poignee en bas a droite (min 240 x 60 px) |
| Faire defiler l'historique | molette ; revenir en bas rearme le suivi du direct |
| Reinitialiser position et taille | `Ctrl+Alt+R` |
| Pause / reprise | `Ctrl+Alt+P` (voir Limites connues) |
| Fermer (arrete tout le pipeline) | bouton `X`, ou `Ctrl+Alt+Q` |

Le panneau grandit avec la transcription jusqu'a 45% de la hauteur d'ecran,
puis cesse de grandir et devient une zone defilante : `overlay.history` borne
la profondeur remontable (400 segments par defaut).

Avec `overlay.click_through: true`, les clics traversent le panneau.
Sous Windows, `Ctrl+Maj+F11` ouvre les réglages même si Teams a le focus,
que les clics traversent le panneau ou non.
Si une autre application réserve ce raccourci, les réglages s'ouvrent au démarrage.
Fermer le panneau le réduit alors dans la barre des tâches. Utiliser `Alt+Tab`
pour revenir aux réglages pendant la session.
Les autres raccourcis exigent que LiveCap ait le focus.

With `overlay.click_through: true`, clicks pass through the overlay.
On Windows, `Ctrl+Shift+F11` opens settings even when Teams has focus,
whether or not clicks pass through the overlay.
If the shortcut is taken, settings open at startup. Closing the panel then
minimizes it to the taskbar. Use `Alt+Tab` to return to settings throughout
the session. Other shortcuts require LiveCap to have focus.

L'overlay est une fenetre `Qt.Tool` sans cadre : par construction elle
n'apparait pas dans la barre des taches Windows, d'ou le bouton `X` et le
raccourci `Ctrl+Alt+Q` comme seuls moyens de fermeture a la souris/clavier.

## Tests

```bash
.venv/Scripts/python.exe -m pytest
```

Les tests GPU (`pytest -m gpu`) exigent une carte compatible CUDA.
Les tests de traduction réelle exigent aussi Ollama et `qwen3:4b-instruct`.

## Architecture

```
capture.py (WASAPI loopback+mic, 16 kHz mono)
   │  AudioChunk
   ▼
audio_q ──▶ AsrSegmenterThread (main.py)
                │  KyutaiStreamingAsr (asr.py) + Segmenter (segmenter.py)
                │  TranscriptSegment (final uniquement, cf CONTRACT.md)
                ▼
            segment_q ──▶ TranslatorThread (translator.py, Ollama qwen3:4b-instruct)
                                │  TranslatedSegment
                                ▼
                            ui_q ──▶ UiFanoutThread (main.py)
                                        │  log transcript (TranscriptLogger)
                                        ▼
                                    overlay_ui_q ──▶ LiveOverlay (main.py, sur Overlay de overlay.py)
```

`main.py` assemble ce pipeline (tache 6) : chaque etage tourne sur son propre
thread (sauf l'overlay, sur le thread principal — Qt l'exige), `--input-wav`
remplace `capture.py` par `WavFeederThread` en amont de `audio_q`, le reste du
pipeline utilise les mêmes files. Le texte en version originale
(callback `on_partial` de `Segmenter`, jamais construit en `TranscriptSegment`
per CONTRACT.md) transite par une queue interne dediee (`partial_q`), drainee
par un second `QTimer` de `LiveOverlay` — jamais par `ui_q`.

## Limites connues

- **Anti-echo v1** : attenuation du micro basee sur le niveau (RMS du
  loopback), pas d'annulation d'echo acoustique (AEC) reelle. Documente dans
  `livecap/capture.py`. Suffisant pour reduire (pas eliminer) la
  retranscription de l'audio des haut-parleurs capte par le micro.
- **Raccourci pause non global** : `Ctrl+Alt+P` (overlay) utilise un
  `QShortcut` avec `Qt.ShortcutContext.ApplicationShortcut` : il fonctionne
  tant que LiveCap Local a le focus, mais PAS quand une autre application
  (Teams) est au premier plan. Un vrai raccourci systeme demanderait
  `RegisterHotKey`/`WM_HOTKEY` (documente peu fiable sur Qt 6.2-6.5, cf issue
  Qt forum citee dans `livecap/overlay.py`) ou une dependance tierce
  (keyboard/pynput/pywin32), hors perimetre v1 (aucune nouvelle dependance).
- **FR/EN uniquement** : modele Kyutai `stt-1b-en_fr` bilingue, detection de
  langue heuristique (stopwords + ratio de caracteres accentues, cf
  `livecap/segmenter.py`) — pas de vraie identification de langue, adequat
  pour ce perimetre uniquement.
- **Resampling capture** : interpolation lineaire (`numpy.interp`), pas de
  polyphase (scipy hors dependances) — legere alteration des hautes
  frequences, sans impact mesure sur la qualite de transcription.
- **Mode live headless** (`--no-overlay` sans `--input-wav`) volontairement
  non supporte pour l'instant : `--no-overlay` exige `--input-wav` (message
  d'erreur explicite dans `main.py`), la capture WASAPI sans affichage
  n'ayant pas de cas d'usage identifie dans le PRD.
- **Diarisation** : hors perimetre v1 (PRD), pas de distinction des locuteurs.

## Resultats mesures (2026-07-18, RTX 5080, torch 2.11.0+cu128)

- ASR streaming (`tests/test_asr_integration.py`) : 16-18 ms/step mesures au
  POC, plafond de sanite teste a < 200 ms/step.
- Traduction Ollama `qwen3:4b-instruct` après préchauffage, latence médiane
  inférieure à 500 ms (`tests/test_translator.py::test_translate_text_live_ollama_latency`).
  The median translation latency target after warmup is below 500 ms.
- Latence bout en bout (1er segment final -> 1ere traduction, mode
  `--input-wav`, `tests/test_e2e.py`) : mesuree systematiquement 140-1780 ms
  selon l'etat de chauffe d'Ollama (premier appel = chargement modele en
  VRAM), toujours trouvee tres en dessous du seuil PRD de 2,5 s.
- Chargement modele Kyutai `stt-1b-en_fr` (cold start) : ~2,4-2,9 s. Bug
  trouve et corrige pendant l'integration (tache 6) : un producteur audio
  (capture ou `--input-wav`) demarrant avant la fin de ce chargement remplit
  la queue bornee `audio_q` et perd des chunks — corrige par un
  `threading.Event` (`AsrSegmenterThread.ready`) que `main.py` attend avant de
  démarrer le producteur. Une erreur de chargement arrête le traitement.
- L'ancien échantillonnage réseau toutes les 200 ms ne permettait pas
  d'exclure une requête HEAD brève. Voir « Modèles et réseau » pour les
  conditions de chargement hors ligne.

## Licence

GNU General Public License v3.0 (voir `LICENSE`).

Ce choix est impose par une dependance, pas par preference : `PyQt6` est
distribue par Riverbank Computing sous GPL v3 ou licence commerciale, et
explicitement PAS sous LGPL
(https://www.riverbankcomputing.com/software/pyqt/). Toute application qui
l'embarque et qui est distribuee doit donc etre GPL v3, ou disposer d'une
licence commerciale Riverbank.

Les autres dependances sont permissives et ne contraignent rien :

| Dependance | Licence |
|------------|---------|
| moshi, pyyaml | MIT |
| torch, soundfile | BSD-3-Clause |
| PyAudioWPatch | Apache-2.0 |
| PyQt6 | **GPL v3 / commerciale** |

Les modeles telecharges a l'execution (Kyutai `stt-1b-en_fr` via Hugging
Face, `qwen3` via Ollama) ont leurs propres licences, independantes de
celle de ce code.

## À propos

Conçu et maintenu par [Kevin Tomas](https://www.custom-digital-services.com/?utm_source=github&utm_medium=readme&utm_campaign=livecap-local), consultant freelance Power Platform et IA Microsoft (Custom Digital Services).
Autres outils gratuits : [www.custom-digital-services.com/outils](https://www.custom-digital-services.com/outils/?utm_source=github&utm_medium=readme&utm_campaign=livecap-local)

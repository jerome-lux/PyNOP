# PyNOP — Journal détaillé des sessions

Ce fichier contient l'**analyse complète** par modèle/bloc : contexte, bugs trouvés
(symptômes + causes), mesures, arbitrages et vérifications. C'est la référence de détail ;
`AGENTS.md` en est le résumé opérationnel (statut des modèles, décisions clés, prochaines étapes).

Les numéros `§N` sont **stables** et référencés depuis `AGENTS.md`.

---

## Modifications apportées (session)

### 1. DeepONet (`pynop/models/deeponet.py`)
- Remplacement de l'indexation manuelle par `nn.Sequential` → corrige `IndexError`,
  `AttributeError`, `NotImplementedError`.
- Logique `scale` flexible : `None` → facteur fixe 1.0 ; `"auto"` → `nn.Parameter`
  initialisé à 1.0 ; numérique → facteur fixe.
- Correction des `SyntaxWarning` (docstrings en `r"""`).

### 2. SIGReg (`pynop/core/loss.py`)
- Vectorisation de la perte SIGReg.

### 3. SwinNO / MultiscaleSWINNO (`pynop/models/SWIN.py` + `pynop/core/blocks.py`)
- **Ménage** : SWIN.py réduit de 1651 → 613 lignes.
  - *Conservés* (modèles + enc/dec) : `SwinNO`, `MultiscaleSWINNO`, `MultiscaleCAEncoder`,
    `MultiscaleCADecoder`.
  - *Déplacés vers `core/blocks.py`* (blocs de base) : `WindowAttention`,
    `WindowCrossAttention`, `AdaptiveSwinBlock`, `PaddedSwinBlock`,
    `BlockCrossAttentionUpsampler`.
  - *Supprimés* (non utilisés) : `CondTransformerBlock`, `SwinEncoder`, `ResidualMLPBlock`,
    `CrossAttentionUpsampler`, `BidirectionalUpsampler`.
- **Bug corrigé** : `PaddedSwinBlock._build_coords` utilisait `.expand(b, -1, -1, -1)` (4
  tailles) sur un tenseur 5D → crash sur tout `pad=True`. Corrigé en
  `.expand(b, -1, -1, -1, -1)`.
- **Design validé** : les blocs **fixent le nombre de fenêtres** `(nw_h, nw_w)` et déduisent
  la taille de fenêtre de l'entrée (`win = H // nw_h`) → invariance de résolution.
  - ⚠️ Contrainte : l'entrée doit être **divisible** par le nb de fenêtres (sinon crash).
    Ajout d'un `assert`/`ValueError` clair dans les deux blocs.
  - ⚠️ Trade-off de coût : `O((H·W)²)` (vs `O(H·W)` du Swin classique) — inhérent au design.
- **Renommage** (clarté) : `winsize`/`windows` → `num_windows` (les paramètres désignaient le
  *nombre* de fenêtres, pas la taille). Affects : `SwinNO.num_windows`,
  `MultiscaleCAEncoder.num_windows`, `MultiscaleCADecoder.num_windows`,
  `MultiscaleSWINNO.enc_num_windows`/`dec_num_windows`. Le notebook
  `notebooks/training_multistep.ipynb` mis à jour en conséquence.
- **Amélioration `WindowAttention`** (implémentation unique conservée) :
  - Remplacé le softmax manuel par `F.scaled_dot_product_attention` (kernel flash /
    fallback math) ; le masque additif décalé est compatible (vérifié : diff ≈ 1.5e-7
    vs référence manuelle, sans masque ≈ 9e-8).
  - Ajout de `qkv_bias` (défaut True) et `attn_dropout`/`proj_dropout` (défaut 0 = aucun
    changement de comportement).
- **Nouveau bloc `SwinBlock`** (`pynop/core/blocks.py`) : version « classique » de VAE
  (fenêtre **taille fixe** `window_size` défaut 7, padding droit/bas vers le multiple
  suivant, fenêtres décalées + masque Swin, maps channels-last `(B,H,W,C)`), **bâti sur la
  `WindowAttention` unique** de PyNOP (RoPE adaptatif via coordonnées absolues,
  `resolution=(H,W)` pour le Nyquist). Les 3 SwinBlocks (`SwinBlock`,
  `AdaptiveSwinBlock`, `PaddedSwinBlock`) partagent désormais cette seule attention.
- **Bug fixé** : `PaddedSwinBlock` (`pad=True`) avec **fenêtre impaire** → crash
  (`h_pad = h + 2·(win//2)` non divisible par `win`). Fix : pad d'un **total exactement
  `win` par axe** (split équitable, symétrique si `win` pair) tout en gardant ≥ `win//2`
  de contexte sur chaque côté.

### 4. LNO (`pynop/models/LNO.py`) — investigation
- **Conclusion** : l'architecture et l'init sont **correctes** (identiques à la référence).
- **Idée reçue écartée** : dans le dépôt de référence
  (`L-I-M-I-T/LatentNeuralOperator`), la méthode `_init_weights` (std=0.0002) est
  **définie mais jamais appelée** (méthode morte) → la référence utilise l'init Kaiming par
  défaut, comme `LatentNO`. L'init « petite » est **instable** (testé : soit ne apprend pas,
  soit explose). **Aucun changement retenu** sur LNO (modifié puis reverté).
- **Cause probable du stagnation** : le *setup d'entraînement* (différences avec la référence :
  loss relatif `LpLoss` vs `MSELoss` brut ; gradient clipping absent ; scheduler
  `ReduceLROnPlateau` vs CosineAnnealing). **À creuser dans la prochaine session** avec le
  script d'entraînement exact de l'utilisateur.

### 5. `LatentGalerkin` — analyse critique + fixes (`pynop/models/LNO.py`, `core/encoding.py`, `core/blocks.py`)

**Contexte** : le modèle comprime le champ dans `M` tokens latents via une *Galerkin
Cross-Attention* (en réalité une **attention linéaire** sans softmax, `out = Q(KᵀV/n)`),
traite en latent, puis décode. Fonctionne, mais **peu adapté aux hautes fréquences**.

- **Analyse — cause racine du défaut HF** (plus fin que « une seule étape ») :
  - L'opérateur est **global et lisse** (passe-bas structurel) : les poids de projection
    sont des fonctions lisses de la position (bornées par la fréquence du PE), appliquées
    *position-by-position* avec la même transformation → **aucun biais spatial local**.
  - Compression de **rang faible** (`M ≪ N`) : les `M` tokens sont un résumé *lisse* ;
    l'information HF non contenue est **perdue** avant le traitement latent.
  - **Pas de skip** : toute la sortie passe par le goulot → elle ne peut exister que dans le
    cône engendré des `M` modes lisses.
  - **Pourquoi « plusieurs passes de Galerkin » ne suffisent pas** : empiler le *même*
    opérateur global lisse ajoute de la profondeur mais **aucun biais local** (c'est
    toujours un passe-bas). Le remède est un opérateur **local** (conv / noyau
    différentiel), pas plus de passes globales.
  - ⚠️ À retenir : le fix pertinent est une **branche locale** (conv 3×3 + skip, ou noyau
    différentiel NeuralOp-style = invariant de résolution, voir TODO `blocks.py`), ou
    augmenter `M`/fréquence PE (moins efficace).

- **Choix du PE** (analyse de `core/encoding.py`, toutes implémentations vérifiées correctes
  sauf `AdaptiveRoPE2D`) :
  - **Retenu : `"adaptive"` (`AdaptiveFourierEmbedding`)** — fréquences = **Nyquist de la
    résolution courante** (adaptatif, déterministe, HF en haute rés., anti-aliasing en basse).
    C'est l'invariance de résolution qui manquait.
  - `"random_ipe"` (ancien défaut) : IPE gaussien **anti-aliasé** (atténuation par
    `cell_size`) → partiellement adaptatif, bon compromis.
  - `"mlp"`/`"siren"` (MLP aux coordonnées) : le plus invariant mais pousse tout le HF sur
    le MLP → plus dur. **SIREN testé sans succès** : `w0=30` fixe (hardcoding), biais
    HF/instabilité, pas d'anti-aliasing.
  - `LatentGalerkin.pe` passé à `"adaptive"` par défaut.

- **Bugs corrigés** :
  1. **`pe_param` inopérant** — les callers passaient `max_freq_val=pe_param` mais `PEBlock`
     ne lisait que `scale`/`max_freq` → paramètre ignoré pour toutes les méthodes fréquence.
     Fix : `PEBlock` (`blocks.py`) accepte désormais `max_freq_val` en fallback
     (`random_fourier`/`fourier`/`ipe`/`random_ipe`/`adaptive`). Vérifié effectif.
  2. **`GalerkinTransformerBlock` crash au build** — défaut `activation=nn.GELU()` (une
     *instance*) puis appel `activation()` → `TypeError`. Cassait tout modèle en mode
     `latent_attention="galerkin"` (LatentGalerkin, LatentTransolver, autoencoder,
     Galerkin.py). Fix : `activation: Callable = nn.GELU` + appel défensif (classe ou
     instance). Vérifié forward+backward.
  3. **`AdaptiveRoPE2D` (RoPE 2D des blocs Swin) band-limitée** — fréq max plafonnée à `π`
     (constante) alors que le Nyquist d'une grille de H points est `π·H/2` ; échelle inversée
     (`h^(-exp)` : la fréquence *diminuait* avec la résolution) ; calcul basé sur la **taille
     de fenêtre** (inférée de `coords.shape`) et non la **résolution de la grille**.
     Conséquence : phase relative max dans une fenêtre = 0.22 cycle (< 1) → positions
     relatives non distinguées. **Fix** : fréquences en log-spacé depuis `Nyquist/base`
     jusqu'au **Nyquist de la grille** (`π·H/2`), nouveau paramètre `base` (défaut 16) ;
     `rotate()`/`WindowAttention`/`AdaptiveSwinBlock`/`PaddedSwinBlock` (2 branches)
     transmettent `resolution=(H,W)`. Vérifié : fréq max s'adapte (H=32 → 50.3 = Nyquist),
     phase relative = 3.5 cycles, RoPE adaptif à la résolution, SwinNO OK.

- **Bug repéré (non corrigé, hors périmètre)** : `ITLNO` (`LNO.py:~169`) —
  `self.ortho_init_weights(self.kernel_mixing, …)` appelé **inconditionnellement** quand
  `orthogonal_init=True` (défaut), mais `kernel_mixing` n'existe que si
  `linear_kernel=False` → `AttributeError` avec les défauts. À corriger dans la session ITLNO.

- **Vérifié** (env. conda `pytorch`) : `LatentGalerkin` (8 PE × 2 latent), `LatentNO`,
  `LatentTransolver`, `AdaptiveSwinBlock`, `PaddedSwinBlock` (pad F/T), `SwinNO` (swin/padded)
  → forward + circulation des gradients OK.

### 6. `ITLNO` — analyse critique + fixes (`pynop/models/LNO.py`)

**Contexte** : transformée intégrale apprenable (bases continues via MLP) → `M` modes latents
→ self-attention en latent → reconstruction spatiale. Même famille que `LatentGalerkin`, mais
avec des bases **trunk (coordonnées) / branch (signal)** et un noyau mixé.

- **Bugs bloquants corrigés** :
  1. **`kernel_mixing` `AttributeError`** — `ortho_init_weights(self.kernel_mixing, …)` appelé
     **inconditionnellement** (`orthogonal_init=True` par défaut) mais `kernel_mixing` n'existe
     que si `linear_kernel=False`. Crasht tout build avec `linear_kernel=True` (défaut).
     Fix : garde `if not linear_kernel:`.
  2. **`pe=None` (défaut) → crash au forward** — `trunk_generator` attendait
     `hidden_channels` et le `mixer` `2*hidden_channels`, mais `pe=None` renvoie les
     coordonnées brutes (2 dim) via `PEBlock(method=None)=Identity`. Fix : `basis_in_ch =
     ndim if pe is None else hidden_channels` câblé dans `trunk_generator` (`in_ch`) et
     `mixer` (`in_ch = hidden_channels + basis_in_ch`). `pe=None` = bases sur coordonnées
     brutes (comportement d'origine du backup).
- **Bugs latents corrigés** :
  3. **`latent_pe` mort** — défini mais **jamais appelé** (le backup l'appliquait via
     `xhat = xhat + PE`) → l'attention latente était **invariante par permutation** (les `M`
     modes indistinguables). Fix : PE latent sur la grille `m1×m2` ajouté à `xhat` avant
     l'attention. Vérifié : les 4 paramètres de `latent_pe` reçoivent maintenant des gradients.
  4. **`basis_mode="cheb"`** — `ChebyshevBasis` reçoit `pe` (256 dim) et utilise `pe[…,:2]`
     comme « coordonnées » (sens faux). Fix : la branche cheb passe les **coordonnées brutes**
     (`trunk_input = coords if basis_mode=="cheb" else pe`).
  5. **Nettoyage imports** — retirés (non utilisés dans `LNO.py`, re-exportés par ailleurs) :
     `SirenBlock`, `SpatioTemporalTransformer`, `AdaptiveLayerNorm`, `AdaRMSNorm`, `add_noise`,
     `MMDLoss`, et `from calendar import c` (import parasite). `F`/`math` conservés (usés par
     `LatentNO`).
- **Normalisation de la transformée (point soulevé) — analysé + amélioré** :
  - **Avant** : forward `xhat = Kᵀx / d` (`d`=norme L2 par mode ⇒ modes unitaires, OK) mais
    inverse `x_rec = K xhat / M` (facteur `1/M` **ad hoc**, incohérent avec le `/d` du forward ;
    le commentaire `# ** F.relu(self.IT_scale_inverse)` montrait que l'échelle apprenable
    d'origine avait été perdue au refactoring).
  - **Fix** : `it_scale_inverse` **apprenable** (init `1/M` ⇒ comportement initial préservé),
    symétrique du pattern `IT_scale_inverse` de `LITBlock`. Vérifié : init `1/64`, reçoit des
    gradients, se met à jour à l'entraînement.
  - **Option plus principielle (à discuter)** : orthonormaliser la base (QR /
    `Newton_Schulz`/`gs_orthogonalization` présents dans `core/utils.py`) ⇒ forward `Kᵀx`,
    inverse `K xhat` = **projection orthogonale propre** sur les modes adaptatifs
    (l'idée « le modèle trouve des bases adaptées, meilleures que Fourier »).
  - Garde `+1e-8` ajoutée à la division par `d` (évite NaN si un mode ≈ 0).
- **Défaut hautes fréquences** : **même cause que `LatentGalerkin`** — opérateur global et
  lisse (passe-bas structurel), compression de rang faible `M≪N`, pas de biais spatial local,
  pas de skip. Le vrai remède : une **branche locale** (conv 3×3 + skip, ou noyau
  différentiel NeuralOp-style, voir TODO `blocks.py`), pas plus de passes globales.
- **Vérifié** (env. conda `pytorch`, `PYTHONPATH` = source) : tous les configs
  (`linear_kernel` T/F, `pe=None`/`adaptive`/`random_fourier`, `basis_mode` cheb/learned,
  `modes` int/sequence, `cond_dim`) → forward fini + backward OK, **aucun paramètre mort**
  hors `branch_generator`/`cond_embedding` (attendu : non utilisés en mode linéaire / sans
  condition). Config exacte du notebook (`linear_kernel=False`, `pe=random_ipe`,
  `basis_mode=free`) → 0 param mort, invariance de résolution 16×16 & 32×32.

### 7. `LatentTransolver` + **branche locale différentielle** (`pynop/models/LNO.py`, `pynop/core/ops.py`)

**Contexte** : `LatentTransolver` utilise la projection Transolver3 (slicing → latent attn →
deslicing) mais ne sous-performait pas le Transolver complet. Cause identifiée : **goulot
d'étranglement informationnel** — une seule projection de rang M ne peut pas exprimer la même
capacité que L compositions de slice→deslice (le Transolver complet retourne en espace spatial
à chaque couche, permettant d'extraire de nouvelles caractéristiques à chaque passe).

- **Vérification Transolver3** : `SlicingBlock` et `DeslicingBlock` sont **partagés** entre
  `TransolverBlockv3` et `LatentTransolver` — le mécanisme central (slicing data-dependent →
  attention latent → deslicing avec les mêmes poids) est identique. ✅ Correct.
- **Nettoyage** : paramètres morts retirés (`use_gumbel_softmax`, `dim`, `verbose`) +
  notebook `training_multistep.ipynb` mis à jour.

#### `FiniteDifferenceLayer` — nouvelle classe dans `pynop/core/ops.py`

Convolution différentielle NeuralOperator-style (Liu-Schiaffini et al., ICML 2024) :

```
K_diff = (K - mean(K)) / h
```

- **Centre le noyau** (soustraction de la moyenne) → annule le DC, opérateur passe-haut.
- **Rescale par 1/h** (h = espacement grille) → invariance de résolution : l'opérateur
  converge vers le même opérateur différentiel continu quand h→0, au lieu de s'annuler.
- Corrige le bug de `ConvFNOBlock` qui référençait `FiniteDifferenceLayer` sans la définir.

#### Branche locale intégrée aux 3 modèles latents

API commune (défaut `n_local_conv=0` = désactivé) :

| Paramètre | Description |
|---|---|
| `n_local_conv` | Nombre de conv différentielles (0 = off) |
| `local_filters` | Filtres par couche (int ou sequence) |
| `local_kernel_size` | Taille noyau (impair, défaut 3) |
| `grid_width` | Largeur domaine physique (défaut 2.0 pour [-1,1]) |

Architecture : `x_out = global_branch(x) + local_branch(x)`

- **`LatentTransolver`** : `x_in` = entrée brute → `FiniteDifferenceLayer` stack
- **`ITLNO`** : `x_in` sauvegardé avant permutation channel-last → `FiniteDifferenceLayer` stack
- **`LatentGalerkin`** : `x` (B,C,H,W) → `FiniteDifferenceLayer` stack

Norm inter-couches : `LayerNorm2d` (channel-first compatible). Activation : `mlp_act`.
Vérifié : forward + backward OK pour tous les configs (0/1/2/3 convs, filtres custom,
kernel 3/5, avec/sans condition).

> ✅ **Installation** : `pynop` est installé **en mode éditable** (`pip install -e .`) —
> les modifications dans l'arborescence source sont vues immédiatement, sans resynchronisation.

### 8. UNet classique (`pynop/models/unet.py`) — réécriture + bug corrigé dans les blocs

**Contexte** : l'ancienne classe `unet` (basée sur `MaxPoolConv`/`InterpolateConvUpSampleLayer`)
est remplacée par une **U-Net « traditionnelle »** (non opérateur neuronal), comme référence
pour `UNO` (voir §13).

**Nouvelle classe `UNet`** (alias backward-compat `unet = UNet`) :
- **Downsampling** : `Conv2d(kernel=3, stride=2, padding=1)` (l'ancien défaut sans padding
  perdait des pixels : 32→15→7→3 au lieu de 32→16→8→4 → crash de concat au décodage).
- **Upsampling** : `PixelShuffleUpsample` (`core/blocks.py`, sub-pixel conv, sans low-pass
  bilinaire), avec fusion skip intégrée (`skip_channels`).
- **Blocs acceptés** (les 4, vérifiés) : `ResBlock`, `BottleneckBlock`, `ConvNextv2Block`
  (étages conv) + **bottleneck transformer** (pile de `TransformerBlock` pre-LN, option
  `use_transformer_bottleneck=True/False`, style TransUNet). Le paramètre `block` est générique
  (classe ou `functools.partial`) ; les blocs sans `out_channels` (ConvNextv2Block) sont
  détectés via `inspect.signature`.
- **Stem** : `ConvLayer` 3×3 (défaut) ou **`PatchEmbed` optionnel** (`patch_size>=2`) — la
  head dé-patch via pixel-shuffle (`factor=patch_size`).
- **Fusion skip** : `fusion="concat"` (défaut) ou `"add"`.
- **Positional encoding du bottleneck** : soit **additif via `PEBlock`** (défaut,
  `method="adaptive"`, Nyquist adaptatif — exigence « PE via `PEBlock` »), soit **rotatif**
  (`rope=True`) via l'option RoPE du `TransformerBlock` unifié (voir §9) — les deux sont
  mutuellement exclusifs. `pe_method=None` **refusé** sans RoPE (l'attention serait
  invariante par permutation). Vérifié : le PE **et** le RoPE ont un effet mesurable.
- **Validation** : `filters`/`repeats` de même longueur, `factor>=2`, `fusion` valide,
  `filters[-1] % n_heads == 0`, et à l'exécution la divisibilité spatiale
  `H,W % (patch_size * 2**(n_stages-1)) == 0` (sinon `ValueError` explicite).
- **⚠️ Bug corrigé dans `ResBlock`/`BottleneckBlock` (`core/blocks.py`)** : le défaut
  `norm=partial(nn.GroupNorm, num_channels=32)` était cassé — appelé via `norm(C)`, il
  produisait `GroupNorm(num_groups=C, num_channels=32)` (mots-clés inversés) → crash pour
  tout `C > 32` et pour les canaux intermédiaires du bottleneck (ex. 8). Corrigé en
  `norm=LayerNorm2d` (ConvNeXt-style, channel-first, **agnostique du nb de canaux** —
  seul défaut robuste face aux mid-channels 8/16 de `BottleneckBlock`). `resnet.py`
  (toujours norm explicite = BatchNorm2d) non affecté.
- **Vérifié** (env. conda `pytorch`) : `pytest tests/test_unet.py` → **22/22 OK** :
  3 blocs × 2 fusions (forward/backward, forme exacte, fini, **aucun paramètre mort**),
  partial-kwargs style notebook, 3 étapes (res 16/64), bottleneck off, PatchEmbed 2/4,
  `TransformerBottleneck` seul, effet du PE, **bottleneck RoPE** (carré + non-carré,
  effet mesurable), `TransformerBlock(rope=...)` seul, alias `RoPETransformerBlock`
  déprécié, erreurs invalides (dont head-dim % 4 pour RoPE), alias.
  Smoke-test des consommateurs du bloc unifié : `SwinNO`, `LatentNO`, `LatentGalerkin`,
  `ITLNO`, `LatentTransolver`, `SpatioTemporalTransformer`, `LatentTemporalTransformerFullAttention`,
  `Transolver` → forward + gradients OK, aucun paramètre mort.
- **Trouvé puis résolu** : `Resnetb` (`models/resnet.py`) était cassé à l'instantiation
  (passe `norm_kwargs=` à `ConvLayer`/`BottleneckBlock`, paramètre inexistant, et
  `norm="bn"` string). → **Supprimé** et remplacé par `Resnet` unifiée (`block_type=
  "bottleneck"`), voir §11.

> ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

### 9. `TransformerBlock` unifié + option RoPE (`core/blocks.py`, `core/encoding.py`, `models/unet.py`)

**Contexte** : il existait **deux** implémentations de bloc transformer (`TransformerBlock` et
`RoPETransformerBlock`), et le bottleneck UNet composait ses propres blocs. Demande : **un seul
bloc `TransformerBlock` avec une option RoPE (`AdaptiveRoPE2D`)**, et mise à jour des classes qui
l'appellent — **périmètre limité aux modèles déjà validés dans AGENTS.md** (SwinNO, famille LNO)
+ `UNet` (les consommateurs hors périmètre — `SpatioTemporalTransformer`,
`LatentTemporalTransformerFullAttention`, `Transolver`, `backup.py` — ne sont **pas modifiés**).

- **`TransformerBlock`** (`core/blocks.py`) : nouveau paramètre `rope: bool = False` (+
  `rope_kwargs`). Si `rope=True`, le bloc possède un
  **`AdaptiveRoPE2D(dim // n_heads)`** appliqué à q/k quand `coords` est fourni (no-op sinon).
  `forward(x, coords=None, mask=None, rope=None, causal_attn=False)` : un `rope` **injecté**
  prend le **pas** sur le RoPE interne du bloc (préserve l'ancien pattern
  `RoPETransformerBlock` : RoPE 1-D temporel + coordonnées temps). `dim // n_heads % 4 != 0`
  avec `rope=True` → `ValueError` explicite.
- **`RoPETransformerBlock`** → **déprécié** : simple sous-classe de `TransformerBlock(rope=True)`
  gardant l'ancienne signature positionnelle `(dim, n_heads, mlp_dim, ...)`. Les callers
  historiques (injection RoPE 1-D) continuent de fonctionner (vérifié). Init aligné sur
  `TransformerBlock` (trunc-normal `std_ini`, pas xavier).
- **`AdaptiveRoPE2D`** (`core/encoding.py`) : ajout de `forward(t, coords, resolution=None)`
  déléguant à `rotate(...)` — rend le RoPE appelable via `rope(q, coords)` (protocole
  d'injection d'`Attention`). Le format 4-D `[B, H, W, 2]` désambiguise les grilles
  non-carrées (Nyquist correct par axe).
- **`UNet`/`TransformerBottleneck`** (`models/unet.py`) : nouvelle option `rope` (et
  `rope_kwargs`) — le RoPE du bloc **remplace** le PE additif `PEBlock` (mutuellement
  exclusifs). Coordonnées passees en 4-D pour les grilles non-carrées. `pe_method` ignoré si
  `rope=True`. Validation head-dim % 4.
- **Vérifié** (env. conda `pytorch`) : tests RoPE (bloc seul carré/non-carré, effet mesurable,
  alias déprécié + injection 1-D, UNet `rope=True` carré 32×32 + non-carré 64×32, erreurs
  head-dim) → tous OK. Smoke : les 8 consommateurs listés en §8 → forward + gradients OK,
  aucun paramètre mort.

### 10. Nettoyage `ops.py` — suppression des classes Shuffling/Unshuffling (`pynop/core/ops.py`, `pynop/core/blocks.py`, `models/resnet.py`)

**Objectif** : enlever de `ops.py` toutes les classes de *pixel-shuffle / pixel-unshuffle*,
conserver l'upsampler `PixelShuffleUpsample` déjà présent dans `blocks.py`, et déplacer dans
`blocks.py` les deux couches de redimensionnement non-shuffle.

- **Supprimées** (de `ops.py`, absentes du package entier) :
  - `ConvPixelUnshuffleDownSampleLayer`
  - `PixelUnshuffleChannelAveragingDownSampleLayer`
  - `ConvPixelShuffleUpSampleLayer`
  - `ChannelDuplicatingPixelUnshuffleUpSampleLayer`
  → `ops.py` ne référence plus `F.pixel_shuffle` / `F.pixel_unshuffle`.
- **Déplacées dans `blocks.py`** (+ docstrings + type hints) :
  - `StridedConvDownsamplingLayer` (conv stride = `factor`)
  - `InterpolateConvUpSampleLayer` (interpolation + conv)
  - toujours exportées au top-level (`pynop.*`) via `core/__init__.py`.
- **Conservée dans `ops.py`** : `MaxPoolConv` (avec docstring ajoutée).
- **Registres nettoyés** (`blocks.py`) :
  - `DOWNSAMPLING_LAYERS = {"stridedconv", "maxpooling"}` (retirés `convpixunshuffle`, `pixunshuffleaveraging`)
  - `UPSAMPLING_LAYERS = {"interpolate"}` (retirés `convpixshuffle`, `duplicatingpixshuffle`)
- **Nouveau helper `make_downsampler(...)`** (`blocks.py`) : instancie la couche de
  downsampling par clé du registre et lève `ValueError` avec une liste des méthodes valides
  si la clé est inconnue (remplace le fallback silencieux `.get(..., StridedConvDownsamplingLayer)`).
- **Blocs modifiés** (`blocks.py`) : `ResBlock` et `BottleneckBlock` — branche
  `pixunshuffleaveraging` supprimée, shortcut construit via `make_downsampler` ; docstrings +
  type hints ajoutés. `PixelShuffleUpsample` conservé (upsampler pixel-shuffle).
- **`models/resnet.py`** : docstrings de `Resnet`/`Resnetb` mises à jour (méthodes valides
  `"maxpooling"` / `"stridedconv"`). `Resnet` fonctionne avec les deux et rejette les méthodes
  supprimées. (`Resnetb`, cassé à l'instantiation, a depuis été **supprimé** et remplacé par
  `Resnet` unifiée — voir §11.)
- **Vérifié** (env. conda `pytorch`) : `pytest tests/` → **48/48 OK** (26 nouveaux tests
  `tests/test_resampling.py` + 22 `test_unet.py`) : registres, suppression des classes, formes +
  gradients de `StridedConvDownsamplingLayer`/`InterpolateConvUpSampleLayer`/`MaxPoolConv`,
  round-trip down/up, `ResBlock`/`BottleneckBlock`/`Resnet` (maxpooling & stridedconv),
  rejet des méthodes supprimées. Smoke : `UBlock`, `UFNOBlock`, `CoDABlock2D`, exports top-level.

### 11. `Resnet` unifiée — suppression de `Resnetb` (`pynop/models/resnet.py`)

**Contexte** : il existait deux classes, `Resnet` (blocs `ResBlock`) et `Resnetb`
(blocs `BottleneckBlock`). `Resnetb` était **cassé à l'instantiation** (passait
`norm_kwargs=` à `ConvLayer`/`BottleneckBlock`, paramètre inexistant, et `norm="bn"`
string). Demande : **supprimer `Resnetb`** et faire en sorte que `Resnet` utilise soit un
`ResBlock`, soit un `BottleneckBlock`, avec le paramètre dédié à la réduction du bottleneck.
Plus propre.

- **`Resnet` unifiée** : nouveau paramètre **`block_type`** (`"basic"` par défaut →
  `ResBlock` ; `"bottleneck"` → `BottleneckBlock`). Valeur inconnue → `ValueError` explicite.
  - **`bottleneck_ratio`** (défaut `4`) : réduction de la largeur mid du bottleneck
    (`mid = out // ratio`) — **uniquement** utilisé en `block_type="bottleneck"`.
  - **`se`** (défaut `False`) : porte Squeeze-and-Excitation dans le bottleneck
    (défaut `False` = ResNet standard, sans SE). Uniquement en `block_type="bottleneck"`.
  - Les scalaires `use_bias`/`norm`/`activation` sont passés **tels quels** à chaque bloc
    (chaque bloc construit son propre tuple via `make_tuple`) — évite le crash
    `make_tuple` (`.append` sur un tuple) quand `ResBlock` (n=2) et `BottleneckBlock` (n=3)
    attendent des longueurs différentes.
- **`Resnetb` supprimé** ; imports inutiles retirés (`make_tuple`, `LayerNorm2d`).
- **Factories** : `resnet18`/`resnet34` → `Resnet` (basic, inchangé) ; `resnet50` →
  `Resnet(block_type="bottleneck")` ; `resnext50` →
  `Resnet(block_type="bottleneck", groups=32, bottleneck_ratio=2)`. `resnet50`/`resnext50`
  fonctionnent désormais (étaient cassés via `Resnetb`).
- **Vérifié** (env. conda `pytorch`) : `pytest tests/` → **62/62 OK** (dont **14 nouveaux**
  dans `tests/test_resnet.py`) : forward+backward `basic`/`bottleneck` (maxpooling &
  stridedconv), `bottleneck_ratio` contrôle la capacité (ratio 2 > 8 en nb de params),
  `se` ajoute des params, routage vers `ResBlock`/`BottleneckBlock`, `resnet18`/`34` = basic,
  `resnet50`/`resnext50` = bottleneck (groups=32, ratio 2), `Resnetb` absent du module,
   `block_type` invalide rejeté. Imports top-level OK (`Resnetb` n'est plus exporté).

### 12. Blocs IT — `SepLITBlock` / `SepNLITBlock` / `LITBlock` (`pynop/core/blocks.py`)

**Contexte** : vérification des trois blocs *Learned Integral Transform* + test des
valeurs d'activation **après la transformée intégrale** (soupçon : la normalisation
constante est peu adaptée). `LITBlock` (utilisé par `ITNet`, supprimé) sert de référence.

**Mesures** (x ~ N(0,1), C=8, m=(8,8), résolutions 16/32/64) :
- La sortie brute de la transformée (avant normalisation) est **O(1–17)** — du bon
  ordre, comparable à l'entrée. Mais la division constante `1/(H·W)` (256/1024/4096)
  la réduisait à **O(2·10⁻³–5·10⁻³)**, soit **~1/50–1/400 du shortcut** (≈0.6) → la
  branche apprise était **morte** (sortie dominée par shortcut + biais du mixer).
  `LITBlock` fait mieux : échelle **apprenable** `sigmoid(IT_scale)` + `RMSNorm` →
  branche IT **O(0.35)** ≈ shortcut, invariante en résolution.
- ⚠️ La base apprise n'est **pas unit-énergie** (norme ~1–2.4, grandit sous-linéairement
  avec H) → l'hypothèse DFT de la constante `1/(H·W)` est fausse.

**Bugs corrigés** :
1. **Layout de la norm** — `SepLITBlock`/`SepNLITBlock` opèrent en channels-first
   `(B,C,H,W)` mais appliqueaient `AdaptiveLayerNorm` (channels-last) →
   `RuntimeError` dès que `out_channels ≠ W`. Fix : défaut `norm=LayerNorm2d`
   (channels-first, normalise sur C).
2. **Sur-normalisation** — remplacé la constante `1/(H·W)` par une échelle **apprenable**
   `(H·W)**sigmoid(IT_scale)` (nouveau paramètre `IT_scale`, init `-1.1` → sigmoid≈0.25,
   sortie IT O(1) à l'init). La `LayerNorm2d` (après le mixer) retire le biais DC et
   renormalise à O(1) → branche IT **O(1)** ≈ shortcut, invariante en résolution.
3. **Mixage de canaux `SepNLITBlock`** — `learned_weights_freq` était
   `(in, out, m1, m2)` alors que l'`einsum "bixy,oixy->boxy"` (et le commentaire)
   attendent `(out, in, m1, m2)` → crash si `in ≠ out` et mauvais mixage sinon.
   Fix : shape `(out_channels, in_channels, m1, m2)` (aligné sur `SepLITBlock`).

**Nettoyage imports** (classes retirées de `blocks.py`, réf. éliminées là où elles
cassaient) : `pynop/models/FNO.py` (retiré `UFNOBlock`/`ConvFNOBlock` de l'import +
`REGISTERED_FNO` + docstring) ; `tests/test_unet.py` (retiré `RoPETransformerBlock` +
son test d'alias + import `RoPE`). Le package `pynop` importe à nouveau.
(`pynop/models/backup.py` référence encore d'anciennes classes mais n'est pas importé.)

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **69/69 OK** (dont **8 nouveaux**
dans `tests/test_lit_blocks.py`) : forward+backward + aucun param mort pour les 3 blocs,
`in≠out` (mixage canaux), norm channels-first, **branche IT O(1) ≈ shortcut**
(ratio 0.1–10), `IT_scale` apprenable et effectif, invariance de résolution. Smoke
`in=4/out=12/m1=6/m2=8` → OK, aucun param mort.

> ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

### 13. UNO — U-Net Neural Operator (`pynop/models/UNO.py`)

**Contexte** : la demande initiale était « une version traditionnelle **et** une version
NO_unet ». La version classique (`UNet`, §8) était déjà faite ; `UNO` est la version
**opérateur neuronal** : un U-Net multi-échelle construit sur les blocs Swin
(`AdaptiveSwinBlock`) avec **skips first-class** entre encodeur et décodeur.

**Architecture** :
```
input (B, Cin, H, W)
→ Stem          : PE (adaptive) + Linear → (B, H, W, D0)
→ Enc stage i   : repeats × (SwinBlock + ShiftSwinBlock)  → skip[i]
→ Down i        : WindowCrossAttention  → (B, H_i, W_i, D_i+1)
→ Bottleneck    : repeats × TransformerBlock (global, plus petite résolution)
→ Up i          : BlockCrossAttentionUpsampler (queries = skip[i], keys/values = z)
→ Dec stage i   : [skip fusion] + repeats × (SwinBlock + ShiftSwinBlock)
→ Head          : RMSNorm + Linear + GELU + Linear → (B, Cout, H, W)
```

**Différences vs `MultiscaleSWINNO`** :

| | MultiscaleSWINNO | UNO |
|---|---|---|
| Skips | Residual interne de l'upsampler (additif) | **First-class** : fusion explicite après self-attention |
| Fusion | Toujours `add` (residual) | Configurable : `"add"` ou `"concat"` (+ 1×1 proj) |
| Bottleneck | Non explicite (output_proj) | **Explicite** : `bottleneck_repeats` × TransformerBlock global |
| API | Encodeur/décodeur séparés | **Symétrique** : un seul objet, stages indépendamment configurables |
| Invariance rés. | Oui (fenêtres fixes, taille déduite) | Oui (idem) |

**Paramètres clés** :
- `enc_num_windows` / `dec_num_windows` : nombre de fenêtres par étape (`None` = global).
  La longueur détermine `n_stages`. Pour garder une taille de fenêtre constante,
  diminuer le nb de fenêtres par `downsample_factor` à chaque stage
  (ex. `[(16,16),(8,8),(4,4)]` avec facteur 2).
- `downsample_factor` : facteur de downsampling par stage (défaut 2).
  Résolution au stage i = `input_res / downsample_factor**i`.
- `model_dim` : int ou `List[int]` (dim par niveau)
- `enc_repeats` / `dec_repeats` : paires de SwinBlocks par étape
- `bottleneck_repeats` : nb de TransformerBlocks au bottleneck
- `skip_fusion` : `"add"` (défaut, ≈ MultiscaleSWINNO) ou `"concat"`
- `cond_dim` : optionnel (conditionnement)

**PE au stem** : l'analyse de la discussion révèle que le RoPE (positions relatives) dans
l'attention couvre déjà le besoin de position pour les poids d'attention. Le PE additif au
stem apporte en plus : (1) information positionnelle pour la **première MLP** (sinon
identique pour des points d'entrée identiques), (2) position **absolue** (utile pour
conditions aux limites positionnelles). Conclusion : **utile mais non strictement
nécessaire** — garder comme défaut, envisager un flag `use_pe` pour un design « pur NO ».

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **99/99 OK** (dont **30 nouveaux**
dans `tests/test_uno.py`) : construction (1/2/3 stages, fusion add/concat, fusion invalide
rejetée, downsample_factor invalide rejeté), forward (carré, non-carré 96×64),
backward (aucun param mort), invariance de résolution (32/64/128), conditionnement,
stages globaux (`None`), validation spatial size. Smoke : `SwinNO` et consommateurs
des blocs partagés → OK.

> ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

---

### 14. FNO — blocs spectraux + modèle (`pynop/core/ops.py`, `pynop/core/blocks.py`, `pynop/models/FNO.py`)

**Contexte** : vérification des blocs FNO (les 3 convolutions spectrales + `FNOBlock` +
modèle `FNO`). Objectif : rendre l'ordre des opérations du bloc cohérent avec les dépôts
de référence (neuralop / Li et al. 2021), tout en gardant la normalisation et
l'activation optionnelles et le choix parmi les **3** convolutions spectrales
(`standard`, `separable`, `tucker`).

**Bugs bloquants corrigés** :
1. **`FNO.forward` crashait à 100 %** — `AttributeError: 'FNO' object has no attribute
   'trainable_pos_encoding'` : le paramètre `trainable_pos_encoding` (et
   `pos_embedding_weights`) avait été retiré de `__init__` lors du cleanup §12 alors que
   le docstring et le `forward` (et le notebook `examples.ipynb`) y faisaient toujours
   référence. Fix : paramètres restaurés (`trainable_pos_encoding`,
   `trainable_pos_encoding_modes`, `trainable_pos_encoding_dims`) + PE spectral
   apprenable re-câblée (resampelée à la résolution d'entrée via `irfftn`).
2. **Tucker + `spectral_compression_factor=None` crashait au build** —
   `TypeError: unsupported operand for /: 'int' and 'NoneType'` (la ligne
   `ranks = (1,1,1)` était morte, immédiatement écrasée). Fix : `None` ⇒ pas de
   compression (facteur `1`), i.e. rangs = `(cin, cout, prod(modes))`.
3. **Clamping de modes qui corrompait l'état** (les 3 convolutions spectrales) — quand
   l'entrée était plus petite que les modes configurés, le `forward` **mutait**
   `self.modes_x/modes_y` (→ warning à chaque appel + module cassé pour *toutes* les
   entrées suivantes) et crashait l'`einsum` (shape des poids fixée à l'init). Fix :
   modes effectifs = `min(configuré, disponible)` appliqués à **l'entrée et aux
   poids** (sous-espace basse fréquence) — aucune mutation d'état, **invariance de
   résolution** (vérifié : même instance, entrée 8×8 puis 32×32 OK).

**Bugs/design corrigés** :
4. **Double activation de `FNOBlock`** — l'activation était appliquée 2× (garde morte
   `if self.activation is not None:` autour d'une 2ᵉ application). Fix : bloc aligné sur
   la référence — `[norm] → spectral_conv → [activation] → pointwise(1×1) → + shortcut`
   — avec **norm** et **activation optionnelles** (`None` pour désactiver). L'activation
   est appliquée **exactement une fois** (entre la conv spectrale et le pointwise).
5. **Fallback silencieux du registre** — `REGISTERED_FNO.get(name, FNOBlock)`
   construisait un `FNOBlock` pour n'importe quelle chaîne (ex. `"UFNO"` du notebook).
   Fix : `ValueError` explicite listant les types valides (`FNO`).
6. **API incohérente** — `modes` int, `hidden_channels` int et `blocks` scalaire
   désormais acceptés (broadcast propre) ; `block_kwargs` n'est plus une default
   mutable ; `dt` conservé (réservé, inutilisé) pour compatibilité d'API.

**Choix de design** :
- Les 3 convolutions spectrales restent disponibles et interchangeables via
  `spectral_layer_type` dans `FNOBlock` **et** le modèle `FNO`.
- `spectral_compression_factor` n'a d'effet que pour `tucker` (ignore pour
  `standard`/`separable`) ; `int` ou séquence de 3.
- `FNOBlockv2` (variante double-résidu, Kossaifi et al.) **supprimée** — retirée de
  `blocks.py`, `FNO.py` (import + registre + docstring), et `tests/test_fno.py`.

**Branche locale high-frequency (`local_conv`)** — nouveau paramètre de `FNOBlock`
et du modèle `FNO` :
- `local_conv: int = 0` — nombre de `FiniteDifferenceLayer` dans la branche locale
  (0 = désactivé). La branche est ajoutée **en parallèle du shortcut**, opérant sur
  l'entrée brute du bloc : `output = main_branch + shortcut(x) + local_branch(x)`.
- `local_kernel_size: int = 3` — taille du noyau (impair).
- `local_grid_width: float = 2.0` — largeur du domaine physique (pour `h = W/(N-1)`).
- Motivation : la branche spectrale est un **passe-bas structurel** (modes bas only) ;
  la conv différentielle (`K_diff = (K - mean(K)) / h`) est un **passe-haut**
  resolution-invariant (NeuralOperator-style, Liu-Schiaffini et al. ICML 2024).
  Ensemble, elles couvrent le spectre complet.
- Implémentation : `nn.Sequential` de `FiniteDifferenceLayer` (in→out pour la 1ʳᵉ,
  out→out pour les suivantes). Gradients vérifiés sur chaque couche.
- Vérifié : `local_conv` 0/1/2/3, `in≠out`, kernel 3/5, invariance de résolution,
  gradient flow, parallélisme au shortcut (zeroing change l'output).

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **140/140 OK** (dont **41
tests** dans `tests/test_fno.py`) : les 3 convolutions (entrée < et > modes, sans
mutation d'état, gradients), `FNOBlock` (3 types spectraux, int modes, norm/activation
optionnelles, `hidden_channels`, invariance de résolution, tucker sans ranks rejeté,
type spectral inconnu rejeté, ordre de référence, **branche locale** 0/1/2/3 convs,
`in≠out`, kernel 3/5, gradient flow, parallélisme shortcut), modèle `FNO` (forward
sans crash, PE apprenable + gradient, PE fixe off, tucker `None`/`2`, separable,
entrées scalaires, **local_conv 0/1/2**, `cond`, bloc inconnu rejeté, invariance de
résolution, grille non-carrée, longueurs incohérentes rejetées). Tous sans paramètre mort.

> ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

### 15. `lightning_model` — réécriture (`pynop/training/lightning_model.py`, `pynop/core/loss.py`)

**Contexte** : le fichier de travail était **tronqué** (55 lignes au lieu de 1188, coupé au
milieu d'une docstring — une réécriture partielle avait perdu le reste). L'objectif de la
session : (1) pouvoir préciser si la sortie du réseau est la **prédiction absolue** ou la
**dérivée**, (2) vérifier `derivative_loss_fn` par défaut, (3) clarifier le code,
(4) vérifier la compatibilité avec l'ensemble des modèles du dépôt, (5) décider, en cas
d'incompatibilité, de modifier le modèle ou de créer un nouveau lightning model.

**1. `predict_derivative` (dérivée vs absolue)** — nouveau champ `TrainingConfig`
(défaut `True` = comportement d'origine) :
- `True` : `out = du/dt` → `preds = u_t + dt·out`.
- `False` : `out = u_{t+dt}` → `preds = out`. La perte dérivée (si active) est alors
  évaluée sur la **dérivée implicite** `(preds − u_t)/dt` — restant un régulariseur
  cohérent dans les deux modes.
- Implémenté une seule fois dans `MultiStepLightningBase._rollout`, partagé par
  `MultiStepNOModel` et `DeepONetModel`.

**2. `derivative_loss_fn` par défaut — vérifié + rendu configurable** :
- Défaut conservé : `NormalizedTimeDerivativeMSE` (nMSE de la dérivée prédite vs
  dérivée finie `(target − previous)/dt`, par canal, invariant d'échelle) — le choix
  est sound. Nettoyé : docstring, paramètre `input` → `previous` (shadowing builtin).
- Rendu **configurable** : `TrainingConfig.derivative_loss_fn` (`None` → défaut) et
  `derivative_loss_weight = 0.0` **désactive** la perte (plus du tout calculée).
- **Cohérence train/val corrigée** : la perte dérivée était calculée seulement à
  l'entraînement ; elle l'est désormais dans les deux boucles (`val_nMSEdt`).
- **RMSE unifié** : la validation utilisait « moyenne des RMSE par sample »,
  l'entraînement « RMSE global » — le même RMSE global est désormais utilisé partout
  (cohérent avec la note du notebook : moyenne sur spatial/canal/batch).

**3. Clarté** :
- `configure_optimizers` était **duplicé 4×** → une seule implémentation dans la
  classe de base (avec `forward`, `_unpack_batch`, normalisation `loss_fn`/`loss_weights`).
- **Fusion des deux classes de base** (`BaseLightningNOModel` — plumbing — et
  `MultiStepLightningBase` — rollout) en une seule `MultiStepLightningBase` : après la
  suppression des wrappers autoencodeur/causal (non utilisés) tous les modules
  Lightning du dépôt sont des wrappers multi-step, donc la base contient à la fois le
  plumbing (modèle, optimizer, config, losses, introspection de signature,
  `configure_optimizers`) **et** la machine multi-step (rollout
  teacher-forcing/AR, curriculum, bruit, BPTT-truncation, logging). Les sous-classes
  (`MultiStepNOModel`, `DeepONetModel`) n'implémentent plus que `_forward_window`.
- **Wrappers supprimés** (non utilisés) : `CausalNOModel`,
  `AutoEncoderModel`/`AutoEncoderModelv2` (+ `AETrainingConfig`). La famille
  SpatioTemporal (`backup.py`) n'est plus couverte par un wrapper Lightning — à
  recréer si besoin.
- **Bugs corrigés** :
  - `default_scheduler_config` utilisait la clé `"name"` alors que
    `configure_optimizers` pop `"scheduler"` → `KeyError` à l'usage. Fix : clé
    `"scheduler"` + classe réelle + `monitor="avg_loss"`.
  - L'extraction des clés Lightning (`monitor`/`interval`/…) était faite **après** la
    construction du scheduler → `TypeError: ReduceLROnPlateau got unexpected kwarg
    'monitor'`. Fix : pop **avant** construction (comportement d'origine restauré).
  - `TrainingConfig.save`/`to_json_dict` intelligents (sér. des loss en noms de
    classe) — perdus dans la version tronquée, restaurés (le notebook appelle
    `train_config.save(...)`).
- Validation : `n_slices > 0`, `detach_grad_steps >= 0`, `dt > 0`.

**4. Compatibilité avec l'ensemble des modèles** (détection par introspection de
`model.forward` ; les mots-clés optionnels ne sont passés **que si acceptés**) :

| Modèle | signature | Verdict |
|---|---|---|
| FNO, LatentNO, LatentGalerkin, ITLNO, LatentTransolver, SwinNO, MultiscaleSWINNO, UNO, Transolver | `(x, cond=None)` | ✅ `MultiStepNOModel` |
| UNet, Resnet, ConvNext | `(x)` | ✅ `MultiStepNOModel` (cond non passé ; **erreur explicite** si le batch en fournit) |
| GalerkinTransformer | `(x, time, residual)` | ✅ `MultiStepNOModel` — `time` passé en `(B,1)` (contrat du modèle), `residual=True` = sortie **absolue** → `predict_derivative=False` |
| **DeepONet** | `(u, y)` — paradigme branch/trunk | ✅ **nouveau `DeepONetModel`** (voir §5) |
| Famille SpatioTemporal (backup.py) | `(x, time, history, ...)` | ⛔ non couvert (wrapper `CausalNO` supprimé, non utilisé) |

**5. Décision « modifier le modèle ou nouveau lightning model » — DeepONet** :
`DeepONet.forward(u, y)` est un paradigme différent (opérateur sur fonction : branch =
valeurs de la fonction, trunk = coordonnées de requête) → **nouvelle classe
`DeepONetModel`** (les modèles ne sont pas modifiés). Mapping :
- branch input = la fenêtre **aplatie** en vecteur fonction `(B, n·C·H·W)`
  (`branchnet[0] = n·C·H·W`) — le layout par-point `(B, H·W, n·C)` **cassait l'einsum**
  de DeepONet (`"ji, ki...->kj..."` exige dim-1 du branch = largeur du trunk),
- trunk input = coordonnées de la grille de sortie `(H·W, 2)` (2-D, sans batch, sinon
  l' MLP du trunk porte un batch et casse l'einsum),
- sortie `(B, H·W)` (ou `(B·H·W, C)` si decoder) → reshape `(B, 1, H, W)`.
`MultiStepNOModel` **refuse** un DeepONet avec un message pointant vers `DeepONetModel`.

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **213/213 OK** (dont **32**
dans `tests/test_lightning_model.py`) : FNO (2 modes + cond + gradients), SwinNO, UNet,
Resnet, GalerkinTransformer (time), UNO, Transolver, LatentNO, DeepONet (2 modes +
mapping branch/trunk + rejet cond), rejet DeepONet dans `MultiStepNOModel`,
formule `predict_derivative` (dérivée/absolue), derivative-loss (défaut / weight 0 /
custom), curriculum AR + feedback AR + bruit, optimizer/scheduler
(`default_scheduler_config` non muté, `ReduceLROnPlateau`), abstraction
`MultiStepLightningBase` (`_forward_window` non implémenté → `NotImplementedError`),
`fit()` end-to-end avec `pl.Trainer`, exports top-level.

> ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

### 16. `IAETBlock` — vérification contre l'implémentation officielle IAE-Net + fixes (`pynop/core/blocks.py`)

**Contexte** : `IAETBlock` (« Non Reversible Non Linear Integral Transform Block ») est le
bloc de la famille IT le plus proche d'**IAE-NET** (« Integral Autoencoders for
Discretization-Invariant Learning », Ong/Shen/Yang, arXiv:2203.05142 ; dépôt officiel
`github.com/IAE-Net/iae_net`, `libs/layers/iae_blocks.py`) : transformée intégrale 2-D
**non linéaire** (noyaux conditionnés sur les données) avec **transformée inverse
indépendamment apprise** (d'où « non réversible »). Comparaison faite contre le code
officiel (`Encoder`/`Decoder`/`TokenConv`, cas 2-D).

**Logique validée comme conforme à l'officiel** :
- Ordre des passes : encodeur W→H, décodeur H→W (ordre inverse) — identique.
- Conditionnement des noyaux d'encodeur : valeurs au point + coordonnée (passage 1),
  valeurs après le passage 1 + coordonnée (passage 2) — identique.
- Conditionnement du décodeur : **compresseur** (`Linear(m→1)`) sur les coefficients
  spectraux, en conservant l'indice de mode qui indexe la ligne utilisée dans le produit
  scalaire et en compressant l'index sommé (vérifié terme à terme contre `compressor_x`/
  `compressor_y`), répété le long de la dimension spatiale de sortie — identique.

**Bugs corrigés** :
1. **Crash entrée complexe** — `xc = … else x.float()` : `.float()` sur un tenseur
   complexe64 **jette la partie imaginaire** (UserWarning) et produit un tenseur *réel* →
   le premier matmul (réel × bases complexes de `ComplexMLPBlock`) lève
   `RuntimeError: expected scalar type Float but found ComplexFloat`. Le bloc était donc
   **inutilisable avec une entrée complexe**. Fix : le bloc opère sur la **partie réelle**
   de son entrée, uniformément pour la transformée et le shortcut (`x_real = x.real if
   x.is_complex() else x`, puis embedding complexe à partie imaginaire nulle) — l'intention
   d'origine (`x.float()` = « rendre réel »), sans le crash. Documenté dans le docstring ;
   sortie toujours réelle. (Le support *plein* complexe — shortcut complexe inclus — reste
   une extension future.)
2. **Shape transposée de `learned_weights_freq`** — construite `(in, out, m1, m2)` alors
   que l'einsum `"bixy,oixy->boxy"` attend `(out, in, m1, m2)` → crash si `in ≠ out`,
   **mixage de canaux erroné sinon** (même bug que `SepNLITBlock`, §12). Fix : shape
   `(out_channels, in_channels, m1, m2)`.
3. **Init morte + init tous-à-un** — `torch.randn(…)` immédiatement écrasée par
   `nn.init.constant_(…, 1.0)` ; des poids 1+0j couplent chaque canal de sortie à la somme
   de tous les canaux d'entrée (amplification O(√C_in) si `in ≠ out`). Fix : init
   Xavier-style complexe `std = (1/(in+out))^0.5` sur parties réelle et imaginaire
   (convention des blocs frères §12).
4. **Norm spectrale manquante → explosion de magnitude avec la résolution** — l'officiel
   applique un LayerNorm (`ln1`) après la 2ᵉ transformée de chaque encodeur/décodeur ; le
   port PyNOP l'avait omis. Mesuré (in=out=8, m=(8,8), x~N(0,1)) : sortie brute de la
   chaîne 0.18 → 0.36 → **5210** et conditionnements du décodeur 0.45 → 1.84 → **68** aux
   résolutions 16/32/64 (les sommes de Riemann non échelonnées divergent, et les noyaux
   inverse *conditionnés sur ces valeurs* étaient pilotés par la magnitude, pas le contenu).
   Fix : `ln_freq = ComplexLayerNorm(-1)` (RMS complexe-safe sur la dim canaux —
   `F.layer_norm` ne supporte pas les complexes ; bien comporté même pour C=1) appliqué à
   la représentation spectrale après l'encodeur, avant le mixage fréquentiel. Après fix :
   représentation spectrale O(0.92–0.93), conditionnements O(0.38–0.39), sortie brute
   bornée (0.07–0.09) et ratio branche-IT/shortcut **0.70 constant** aux résolutions
   16/32/64.
5. **Échelle finale fixe `1/(h·w)`** — remplacée par l'exposant **apprenable**
   `(H·W)**sigmoid(IT_scale)` (init `-1.1` → sigmoid≈0.25), convention de la famille §12 ;
   le facteur constant supposait une base unit-énergie (faux pour une base apprise) et,
   avec `norm=None`, faisait décroître la sortie en 1/N².

**Notes de design (écart assumés vs l'officiel, documentés dans le docstring)** : bases
complexes (`ComplexMLPBlock`) au lieu de réelles ; coordonnées `[-1,1]` au lieu de `[0,1]` ;
grilles **non carrées** supportées (l'officiel 2-D suppose des grilles carrées) ; branche
unique (le chemin Fourier parallèle et les connexions denses vivent dans le wrapper modèle
officiel `TokenDenseBlock`, pas dans le bloc).

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **219/219 OK** (dont **6 nouveaux**
dans `tests/test_lit_blocks.py`) : forward+backward sans param mort, `in≠out` (4→12) +
shape des poids, entrée complexe (pas de crash, pas de warning, `block(z) == block(Re z)`),
norm spectrale O(1) et invariante en résolution (hook sur `ln_freq`, 16/32/64), ratio
branche-IT/shortcut ∈ [0.1, 10] constant en résolution, `IT_scale` apprenable + effectif,
grille non carrée 32×48, chemin `norm=None`.

### 17. `Transolver` — analyse + fixes des blocs et du modèle (`pynop/models/transolver.py`, `pynop/core/blocks.py`)

**Contexte** : le wrapper `Transolver` expose trois familles de blocs via `mode` :
- `"linear"` → `LinearNOBlock` (attention linéaire canonique, « Transolver is a Linear
  Transformer », arXiv:2511.06294) ;
- `"t3"` → `TransolverBlockv3` (Transolver-3, arXiv:2602.04940 — voir **correction** ci-dessous) ;
- attention physique Gumbel-Softmax → `TransolverBlock` (Transolver / Transolver++ officiel).

Références vérifiées : `thuml/Transolver_plus@b2f656d` (`Physics_Attention_1D_Eidetic`,
`Transolver_plus_block`) ; `thuml/Transolver@main` (`Physics_Attention.py`,
`PDE-Solving-StandardBenchmark/model/Transolver_Structured_Mesh_2D.py`) ; `HiPRL/LinearNO@main`
(`Standard_PDE_Benchmark/model/LinearAttnNeuralOperator.py`) + Eq. (1)–(9) d'arXiv:2511.06294v3 ;
**`lbruand-db/distributed-transolver3@main`** (`transolver3/physics_attention_v3.py`,
`transolver3/transolver3_block.py`) + arXiv:2602.04940 pour le bloc v3.

> ⚠️ **Deux papiers distincts, initialement confondus** : *Transolver-3* (arXiv:2602.04940) et
> *LinearNO* (« Transolver is a Linear Transformer », arXiv:2511.06294). Le mécanisme de slicing
> `w` + normalisation diagonale appartient à la famille Transolver (arXiv:2402.02366) ; LinearNO le
> *reformule* en attention linéaire canonique (softmax asymétriques, pas de matrice `w` explicite).

**Bugs corrigés** :
1. **Dispatch des modes — `elif "t3":` toujours vrai** (`models/transolver.py`) : la condition
   testait la vérité d'une chaîne non vide → tout mode ≠ `"linear"` (y compris une faute de
   frappe) construisait silencieusement des `TransolverBlockv3`, et la branche attention physique
   était **inaccessible**. Fix : dispatch explicite `"linear"` / `"t3"` / `"physics"`, avec
   `ValueError` listant les modes valides sinon.
2. **`ln1` morte dans `TransolverBlock`** : le forward calculait `x_mid = self.ln1(x)` puis
   l'écrasait immédiatement par `self.in_project_x(x)` — la norme n'était jamais appliquée
   (grads poids/biais None). La référence officielle fait `fx = Attn(ln_1(fx)) + fx`. Fix :
   `in_project_x(lin1(x))` — pre-norm avant projection, comme l'officiel.
3. **Dropout non utilisé dans `TransolverBlock`** : `self.dropout` était créé mais jamais appelé
   (le paramètre `dropout` du modèle n'avait aucun effet). Fix : appliqué sur la sortie attention
   projetée, avant l'ajout résiduel (`dropout(proj(ln2(out))) + x`) — même position que le
   `to_out = Linear + Dropout` de l'officiel.
 4. **Ordre des opérations dans `SlicingBlock` (biais)** : le code faisait
    `linear1(bmm(wᵀ, x)) / d` (projection *après* la somme pondérée) alors que le slicing de la
    famille Transolver définit `s_j = Σ_i w_ij v_i / d_j` avec `v_i = Linear(V)(h_i)` calculé
    **avant** la moyenne. Avec un terme de biais, les deux ordres diffèrent : projeter après échelle
    le biais par `1/d_j` au lieu de l'ajouter une fois par slice (diff max mesurée 0.296). Fix :
    `bmm(wᵀ, linear1(x)) / d`. Affecte aussi `LatentTransolver` (`LNO.py`) qui réutilise ces blocs —
    re-vérifié après fix. *(Citation corrigée en §17b : le mécanisme est celui de la famille
    Transolver / Transolver-3, pas l'Eq. (3) d'arXiv:2511.06294.)*
5. **Paramètres du modèle ignorés en mode `"t3"`** : `dropout` (durci à 0.1) et `activation`
   (GELU durci) n'étaient pas transmis à `TransolverBlockv3`. Fix : paramètre `activation` ajouté
   au bloc ; les deux sont maintenant propagés depuis le modèle.

**Vérifié correct (inchangé)** :
- Math de `LinearNOBlock` : conforme aux Eq. (8)–(9) et au code officiel (`softmax(q, dim=M)`,
  `softmax(kᵀ, dim=N)`, forme factorisée `φ(Q)(ψ(K)ᵀV)`), diff max 0.0 ; sommes de lignes = 1.
- `DeslicingBlock` : projeter les slices avant deslice est **exactement** équivalent à deslice puis
  projection (lignes de `w` somment à 1 → le biais passe inchangé).
- Structure fusionnée de `TransolverBlock` (`proj = MLPBlock(inner→dim)` au lieu du
  `to_out + mlp` séparés de l'officiel) : simplification assumée, architecture conservée.
- `_init_weights` écrasant l'init orthogonale de `in_project_slice` : même comportement dans la
   référence officielle (re-init globale après construction des blocs) — conservé tel quel.

**Nettoyage** : suppression du code mort `MHSlicingBlock`/`MHDeslicingBlock` (variantes multi-têtes
nulle part utilisées, y compris dans les notebooks) ; imports inutilisés retirés de
`models/transolver.py` (`math`, `partial`, `F`, `Sequence`, `TransformerBlock`, normes et activations
ré-exportées, `print_stats`) ; commentaires corrompus réparés (`?`, `r�sidue`) ; docstrings ajoutés
aux classes modifiées.

#### 17b. Correction — `TransolverBlockv3` réécrit comme port fidèle de Transolver-3 (arXiv:2602.04940)

**Constat** : la première vérification (§17) avait comparé le bloc v3 à *LinearNO*
(arXiv:2511.06294) — **mauvais papier**. Contre la vraie référence
(`lbruand-db/distributed-transolver3` : `PhysicsAttentionV3` + `Transolver3Block`), l'ancien bloc
PyNOP déviateur sur 4 points :

| Aspect | Référence (papier) | Ancien bloc PyNOP |
|---|---|---|
| Poids de slicing | **par tête** : `w [B,H,N,M]` via `Linear(C → H·M)` init orthogonale | jeu unique `[B,N,M]` partagé entre têtes |
| Température | apprenable **par tête** `[1,H,1,1]`, init 0.5, clamp `[0.1, 5]` | scalaire `softplus(θ)+0.05` (init ≈ 1.05) |
| Attention en espace-slice | une seule couche SDPA sur les M slices/tête (`to_q/k/v: D→D`, partagés entre têtes), **sans FFN** dans le module | pile de `TransformerBlock` complets (MHA + FFN 4D) avec layout de têtes pynop |
| Deslice / composition du bloc | `slice_linear3` par slice puis **concaténation des têtes** (`C = H·D`, asserté) ; bloc = `Attn(ln1(fx))+fx` puis `mlp(ln2(fx))+fx` (MLP séparée, ratio 1 dans le modèle de réf.) | projection unique `D→C` + scatter poids partagés ; un seul pre-norm, résidu autour de tout, FFN dans les TransformerBlocks |

**Fix** : `TransolverBlockv3` réécrit (`core/blocks.py`) comme port fidèle — signature
`(dim, heads, dim_head=None, slice_num, mlp_ratio=1, dropout, activation)`, avec assert
`dim == heads * dim_head`. Tiling et state-caching **volontairement absents** (optimisations
mémoire/inférence mathématiquement identiques au chemin standard — confirmé par lecture du code de
référence : accumulation `s_raw`/`d` par tuile puis mêmes opérations en espace-slice). L'init
orthogonale de `in_project_slice` est écrasée par la re-init globale du wrapper (trunc-normal 0.02) —
**même comportement que le modèle de référence**, qui fait pareil.

**Non modifié** : `SlicingBlock`/`DeslicingBlock` (forme à jeu unique, utilisés par
`LatentTransolver`) — leur docstring cite désormais Transolver-3 / la famille Transolver au lieu de
LinearNO ; le docstring de `LinearNOBlock` est complété (titre complet + arXiv:2511.06294 +
mécanisme des softmax asymétriques Eq. 8–9).

**Vérifié** (env. conda `pytorch`) : `pytest tests/` → **247/247 OK** (dont **28** dans
`tests/test_transolver.py`, +4 nouveaux) : référence manuelle complète du bloc v3 (slicing par tête,
SDPA, concat des têtes, MLP séparée), poids par tête distincts entre têtes avec lignes sommant à 1 sur
M, température clampée `[0.1, 5]` vérifiée aux deux bornes, assert `dim == H·D`, dispatch par mode +
rejet des modes inconnus, shapes forward des 3 modes ± conditionnement, flux de gradient vers tous les
paramètres (aucun param mort), grad non nul sur `ln1` (`TransolverBlock`), dropout réellement sur le
chemin, `SlicingBlock` conforme et distinct de l'ordre buggé, équivalence deslice, attention linéaire
 manuelle pour `LinearNOBlock`, propagation dropout/activation dans les 3 modes, aucune mutation d'état
 entre résolutions 16×16 / 24×20.

 > ✅ `pynop` est installé en mode éditable (`pip install -e .`) — les modifications source sont vues immédiatement.

### 18. `train.py` — driver d'entraînement CLI, réécriture complète (`pynop/training/train.py`, `configs/`, `tests/test_train_cli.py`)

**Contexte** : l'ancien `pynop/training/train.py` (boucles torch brutes `train_step` /
`train_unrolled` / `CoDANO_training` + TensorBoard) ne reproduisait pas le protocole des
notebooks PDEBench (curriculum AR, losses multiples pondérées, régulariseur de dérivée,
checkpoints conditionnés). Rien n'importait ces fonctions (vérifié par grep) → remplacement
total. Le nouveau module est un **driver config-driven** qui réutilise `MultiStepNOModel` /
`DeepONetModel` (§15) — aucune logique de rollout dupliquée, pas de visualisation/évaluation :
entraînement uniquement.

**CLI** :
```bash
python -m pynop.training.train MODEL_CONFIG.json TRAINING_CONFIG.json [--pretrain] \
    [--device auto|cuda|cpu] [--output-root DIR] [--resume CKPT] [--init-from CKPT]
```
- `--pretrain` → section `"pretraining"` de TrainingConfig ; sans le flag → `"fulltraining"`.
- `MODEL_CONFIG.json` : `{name?, model, params}` — `model` = classe de `pynop.models` (ou
  chemin pointé) ; les chaînes d'activation (`"GELU"`, …) sont résolues en classes `nn.*`.
- `TRAINING_CONFIG.json` : `input_steps` + section **`dataset`** (type, path, batch_size,
  num_workers, load_in_ram, shift/scale, split_ratio, random_seed — pour l'instant
  `"pdebench"` uniquement) + `shared_params` (timestep, loss_weights, temporal_weighting,
  detach_grad_steps, derivative_loss_weight, predict_derivative, noise_level,
  time_normalization) + `losses` (liste `{name, params}` résolue dans `core.loss` puis
  `torch.nn`) + `optimizer` / `scheduler` + `trainer` (clip grad, log_every_n_steps) +
  `output` (root/experiment) + `loggers` (`csv`, `tensorboard`) + les deux sections de phase.
- Phases : `delta_ts`, `min_id`/`max_id`, `n_samples`, `lr`, `max_epochs`, `start_AR` /
  `final_AR`, `min_AR_steps` / `max_AR_steps` (+ override optionnel `scheduler`). La fenêtre est
  dérivée : `window_size = max_AR_steps + input_steps + 1`. Le split train/val se fait sur les
  **IDs de simulation** (shuffle seedé, troncature à `n_samples`, ratio) — identique aux
  notebooks → les deux phases partagent le même sous-ensemble.
- Scheduler : tokens `"$total_steps"` / `"$steps_per_epoch"` remplacés par
  `max_epochs * len(train_loader)` / `len(train_loader)` ; OneCycleLR sans `max_lr` → `lr` de la
  phase (comme les notebooks). Format dict transmis tel quel à `configure_optimizers`.

**Politique de checkpoints** (répertoire
`<root>/<experiment>/<logdir phase>/<name modèle>/<input_steps>steps_<timestamp>/`) :
- `last.ckpt` — sauvegardé **à chaque époque dès la première** (écrasé) : on a toujours les
  poids de la dernière époque (reprise après crash, warm-start phase 2 ← `last.ckpt` phase 1).
- `best_RMSE.ckpt` / `best_val_RMSE.ckpt` (top-k=2, fichiers secondaires `-vN`) — le monitoring
  ne démarre qu'**à l'époque où le rollout atteint le max de pas AR** (`epoch >= final_AR`) :
  pendant la rampe du curriculum les métriques d'époques successives ne sont pas comparables.
  Si `final_AR >= max_epochs`, aucun best n'est écrit (warning affiché au démarrage).

**Bugs corrigés en route** :
1. **`CurriculumCheckpoint` contourné sous Lightning 2.x** (`training/lightning_model.py`) :
   l'ancienne implé ne gérait que `on_validation_end`, mais avec PL ≥ 2 (ici 2.6) et
   `val_check_interval=1` (défaut), la sauvegarde se fait dans **`on_train_epoch_end`** → le gate
   était inopérant (best écrits dès l'époque 0). Fix : le gate est appliqué dans
   `_should_skip_saving_checkpoint`, le point de passage commun à tous les hooks de sauvegarde
   (+ `on_exception`), et les checkpoints du driver passent `save_on_train_epoch_end=False` pour
   épingler la sauvegarde en fin de validation (les deux métriques `RMSE`/`val_RMSE` y sont
   disponibles).
2. Ancien module : boucles non utilisées par le protocole NO multi-étapes — supprimées
   (`train_step`, `test_step`, `train`, `adversarial_train`, `train_unrolled`,
   `CoDANO_training`) ; récupérables dans l'historique git si besoin.

**Vérifié** (env. conda `pytorch`, torch 2.14 / PL 2.6) :
- `pytest tests/` → **262/262 OK**, dont 15 nouveaux (`tests/test_train_cli.py`) : parsing CLI,
  sélection de phase, builders (losses/optimizer/scheduler/tokens), split déterministe des IDs,
  et 4 runs end-to-end CPU sur un HDF5 PDEBench synthétique — politique de checkpoints vérifiée
  dans les deux sens (gate atteint → best présents ; gate non atteint → `last.ckpt` seul) +
  warm-start `--init-from`.
- Smoke test GPU sur le vrai dataset (`133017.hdf5`, FNOvanilla 1.64 M params, 8 sims,
  fenêtre 21) : losses DWMSE+Spectral+Sobolev (poids 1e4), dérivée `NormalizedTimeDerivativeMSE`,
  OneCycleLR (div_factor 1e3 → pic à lr phase), RMSE par pas AR loggés (`step_1..step_10`),
  `last.ckpt`/`best_RMSE.ckpt`/`best_val_RMSE.ckpt` + configs et `run_info.json` écrits.
- Reprise après crash : run 2 époques interrompu (SIGINT) à ~52 % de l'époque 1 →
  `--resume last.ckpt` avec la même config reprend exactement à l'époque 1 et termine.
  ⚠️ Limite inhérente au protocole : un resume OneCycleLR exige le **même nombre total de pas**
  (on ne peut pas augmenter `max_epochs` après coup — le schedule est figé).

**Exemples** : `configs/model_FNOvanilla.json` + `configs/training_PDEBench.json` reproduisent à
l'identique les paramètres des notebooks (`/run/media/jlux/SSD2/pyNOP`) — prétraining 40 sims /
t∈[0,50] / stride 2 / lr 2e-4 / 300 époques / AR 2→10 sur [0,200], fulltraining 400 sims / tout t /
stride 4 / lr 1e-4 / 100 époques / AR fixe 10.

 ### 19. `eval.py` — driver d'évaluation CLI : rollout autorégressif **trajectoire complète** + métriques de champ (`pynop/training/eval.py`, `pynop/training/metrics.py`, `tests/test_eval_cli.py`)

**Contexte** : demande utilisateur — un module compagnon de `train.py` (§18) qui charge un
checkpoint entraîné et évalue sur des **trajectoires non utilisées pendant l'entraînement**.
Précision importante apportée par l'utilisateur (oct. 2026) : le protocole d'évaluation doit être le
**rollout autorégressif de la trajectoire complète**, à l'identique des cellules `## Multi-step model eval`
des notebooks PDEBench (`/run/media/jlux/SSD2/pyNOP/training_*_PDEBench.ipynb`) : pour chaque simulation,
le modèle reçoit les `input_steps` premiers snapshots et prédit **tous** les pas suivants jusqu'à la fin de
la trajectoire (fenêtre glissante sur ses propres prédictions) ; les erreurs sont moyennées sur toutes les
trajectoires et tracées en fonction du pas de temps. La première version (évaluation par fenêtres stride,
`window_size = max_AR_steps + input_steps + 1`) a été **remplacée** par ce protocole.

**Protocole d'évaluation** :
- Pour chaque simulation du split : chargement de la trajectoire complète sur `[min_id, max_id]` de la
  phase (cropping + `(x + shift) * scale`, espace modèle), rollout AR via `_rollout(training=False)` —
  1ʳᵉ prédiction teacher-forcée sur la fenêtre ground truth, toutes les suivantes autorégressives
  (identique au notebook ; le notebook s'arrête un frame avant la fin, ici on prédit **jusqu'au dernier**).
- `S = T_avail − input_steps` prédictions par trajectoire ; l'index de pas k (0-based) cible le frame
  absolu `t = min_id + input_steps + k` pour toutes les trajectoires → la courbe par pas est poolée sur
  **l'axe temps absolu** (les traj. de longueurs différentes contribuent simplement moins de pas).
- Batchs : les IDs sont groupés par longueur égale puis chunkés en `batch_size` (`_group_by_length`) —
  mémoire O(batch × T) seulement, car chaque prédiction est consommée immédiatement via le callback
  `_rollout(on_step=...)` (mémoire constante, pas de stockage des champs).

**Choix des métriques** (`pynop/training/metrics.py`) — toutes calculées sur les champs en
**espace modèle**, tenseurs channels-first `(..., C, H, W)` :
- **nRMSE = relative L2** (le « normalized RMSE » de PDEBench, `pdebench/models/metrics.py::metric_func`) :
  par échantillon ET canal `‖pred − target‖₂ / ‖target‖₂` (normes sur les dims spatiales), moyenné.
  **Invariante d'échelle** ; pour des champs normalisés à moyenne nulle `(x−μ)/σ`, le dénominateur est
  exactement l'écart-type du champ → métrique toujours significative (c'est ainsi que PDEBench l'utilise).
  Les normalisations par `mean(target)²` dégénèrent sur les champs à moyenne nulle → **délibérément non utilisées**.
- **R²** par échantillon/canal : `1 − ‖err‖² / ‖target − mean_spatial(target)‖²`, centrage **spatial
  uniquement** (pas global). Invariante à toute rénormalisation affine (translation ET échelle) → la plus
  sûre pour les datasets à moyenne nulle ; identité exacte par unité : `R²_{i,c} = 1 − nRMSE²_{i,c}` quand
  le champ est à moyenne nulle par canal.
- **Bande spectrale** : `rfftn` orthonormale sur `(H, W)`, énergie d'erreur groupée par coquilles radiales
  en **unités d'index de bin FFT** (`k = sqrt(iy² + ix²)`, `iy = min(k, h−k)` — l'ordre fft), bandes par
  défaut `[0,4) / [4,12) / [12,+∞)` = `iLow=4`/`iHigh=12` de PDEBench. Par défaut **relative**
  (`‖F(err)_bande‖₂ / ‖F(target)_bande‖₂` par unité, moyenné — généralisation spectrale du nRMSE, donc
  invariante d'échelle) ; mode absolu (énergie brute, plus proche de l'erreur Fourier raw de PDEBench) via
  `relative_spectral=False`. ⚠️ Les bornes sont des indices de coquille **dépendants de la résolution**
  (comme chez PDEBench), pas des fréquences physiques.
- **`FieldMetricAccumulator`** : accumulation incrémentale (mémoire constante) avec **pooling exact** sur
  toutes les unités — jamais une moyenne de moyennes ; courbe **par pas AR** maintenant complète : RMSE,
  MAE, R² et nRMSE à chaque index de pas (+ bandes spectrales par pas si `track_per_step_spectral=True`,
  défaut ON côté eval — coût quasi nul car les FFT sont déjà calculées pour le pooling global). Deux API :
  `update(preds_list, targets_list)` (liste complète des pas d'un batch) et **`update_per_step(p, t, step)`**
  (un pas à la fois avec index explicite — utilisé par l'eval via `on_step`, indispensable pour ne pas
  tout pooler au pas 0). `compute_field_metrics` = wrapper one-shot équivalent.

**Driver CLI** (`pynop/training/eval.py`) :
```bash
python -m pynop.training.eval MODEL_CONFIG.json TRAINING_CONFIG.json --checkpoint PATH \
    [--split val|test] [--n-test N] [--pretrain] [--device auto|cuda|cpu] \
    [--batch-size B] [--max-sims S] [--no-plots] [--output-dir DIR]
```
- Mêmes configs que l'entraînement ; la section de phase fournit la **plage temporelle** (`min_id`/`max_id`).
  `--max-windows` (protocole fenêtres) remplacé par `--max-sims` (cap sur le nombre de trajectoires).
- **Sélection du jeu d'évaluation** (`select_eval_ids`, inchangée) :
  - `--split val` (défaut) : le split validation du protocole — disjoint de l'entraînement par construction.
    Si un `run_info.json` (§18) est trouvé à côté du checkpoint, ses `train_ids`/`val_ids` stockés sont la
    **source de vérité** (robuste au drift de config après entraînement).
  - `--split test` : les premières `n_test` IDs du **pool inutilisé** — IDs jamais dans aucune phase
    (au-delà de `n_samples` dans l'ordre du shuffle seedé, même protocole RNG que `train.py`). Repli sur le
    split val (avec warning) si le pool est vide. Garde-fou : chevauchement eval/train → `RuntimeError`.
- **Inférence** : wrapper Lightning sans optimizer (`optimizer` optionnel dans
  `MultiStepLightningBase.__init__`), `TrainingConfig` d'inférence (losses désactivées, bruit 0, BPTT off,
  `predict_derivative`/`dt`/normalisation temporelle repris de `shared_params`). Nouveau callback
  `_rollout(on_step=...)` : chaque prédiction détachée `(B, C, H, W)` est remise au callback immédiatement
  (l'eval l'accumule via `update_per_step`) — pas de liste de champs en mémoire sur les longs rollouts.
  `DeepONetModel` vs `MultiStepNOModel` choisi via `_is_deeponet`. Trajectoires trop courtes
  (`T_avail ≤ input_steps`) : warning + skip.
- **Sortie** (à côté du checkpoint ou `--output-dir`) :
  - table formatée sur stdout (métriques scalaires, bandes spectrales, résumé condensé de la courbe par pas
    — first/min/max/last avec le temps absolu) ;
  - `eval_results_<split>.json` auto-contenu : métriques scalaires, **courbes complètes par pas**
    (`step`, `time`, rmse/mae/r2/nrmse + bandes spectrales), bookkeeping (checkpoint, phase, split effectif,
    source des IDs, IDs évalués + train_ids en audit, longueurs de trajectoires, total prédictions) ;
  - **graphiques** (`plot_error_evolution`, labels **en anglais**, matplotlib Agg) :
    `eval_error_evolution_<split>.png` (grille 2×2 : RMSE / nRMSE / MAE en échelle log + R², vs time step)
    et `eval_spectral_evolution_<split>.png` (erreur spectrale par bande radiale vs time step, log).
- Section optionnelle `"eval"` de TrainingConfig : `spectral_bands` (défaut PDEBench),
  `spectral_relative` (défaut true), **`per_step_spectral`** (défaut true — bandes par pas pour les plots),
  `n_test` (taille du split test).

**Bugs corrigés en route** :
1. `radial_frequency_grid` initialement en **cycles/échantillon** (`fftfreq`) → remplacé par l'**index de bin
   FFT** (coquilles de PDEBench), docstrings alignés.
2. `r_squared` initialement centrée globalement → refaite **par (échantillon, canal)** avec centrage spatial
   uniquement (identité `R² = 1 − nRMSE²` vérifiée numériquement).
3. `pynop/training/__init__.py` : import mort `from .callbacks import *` supprimé ; `from .eval import *` ajouté.
4. **Écrasement de l'index par pas** (refonte trajectoire complète) : appeler `update([p],[t])` une fois par
   pas poolait tout au pas 0 (l'index s est la position dans la liste passée) → ajout de `update_per_step(p, t, step)`
   avec index explicite + compteur par batch côté eval.
5. **Sous-comptage des prédictions en batch** : `_rollout` renvoie `num_predictions` **par trajectoire**
   (le compteur s'incrémente une fois par pas de boucle, pas par élément du batch) → `total_predictions += n × B`.

**Vérifié** (env. conda `pytorch`) :
- `pytest tests/` → **286/286 OK**, dont 24 dans `tests/test_eval_cli.py` : invariances des métriques,
  identité par unité `R² = 1 − nRMSE²`, grid radial, pooling exact one-shot ≡ incrémental, courbe par pas
  (rmse/mae/r2/nrmse + bandes spectrales via `update_per_step`), sélection des splits, chargement de
  trajectoires (cropping `[min_id, max_id]`, normalisation `(x+shift)*scale`, groupage par longueur/batchs),
  génération des figures (contenu non vide vérifié) et **3 runs end-to-end CPU** sur HDF5 synthétique :
  1 époque de prétraining → évaluation du split val (IDs du `run_info.json`), du split test (disjoint de train
  ET val, 2 traj. en un batch) et via l'entrée CLI `main()` — courbe par pas de longueur `T − input_steps`,
  mapping temps absolu vérifié, PNG écrits.
- Validation multi-chunks dédiée : 2 trajectoires × 38 pas avec `batch_size=1` (2 chunks) → pooling par pas
  correct entre chunks ; identité globale `RMSE = sqrt(mean_k(RMSE_k²))` et `nRMSE = mean_k(nRMSE_k)` vérifiées.

### 20. Configs JSON pour tous les modèles PDEBench (`configs/`)

**Contexte** : demande utilisateur — maintenant que `train.py` (§18) est fonctionnel, créer les configs
associées à **chaque modèle** des notebooks `/run/media/jlux/SSD2/pyNOP/training_*_PDEBench.ipynb` :
un fichier de config modèle par modèle + **un seul** fichier training partagé (mêmes paramètres
d'entraînement pour tous).

**Fichiers créés** (`configs/model_<name>.json`, `name` = nom d'exécution des notebooks, donc le même
répertoire de logs `<root>/<experiment>/<phase>/<name>/10steps_*`) :

| Fichier | Classe | Notebook source | Particularité |
|---|---|---|---|
| `model_FNOvanilla.json` | `FNO` | training_FNOvanilla_PDEBench.ipynb | modes (32,32), **5 blocs** / hidden 20×5 — écart volontaire au notebook (4 blocs/1.64 M → 2.05 M), spectral standard |
| `model_tuckerFNO.json` | `FNO` | training_tuckerFNO_PDEBench.ipynb | modes (24,24), hidden 48×4, **tucker** factor 2 |
| `model_ITLNO.json` | `ITLNO` | training_ITLNO_PDEBench.ipynb | modes 16, basis "free", pe random_ipe(10) |
| `model_LNO.json` | `LatentNO` | training_LNO_PDEBench.ipynb | d_model 128 / modes 256, **pe "adaptive"** (notebook : random_fourier(10)), mlp_layers 1, transformer_mlp_factor 2, std_init 0.02 |
| `model_LatentGalerkin.json` | `LatentGalerkin` | training_LatentGalerkin_PDEBench.ipynb | modes 256, latent_attention "vanilla", **pe "adaptive"** (notebook : None), std_init 0.1 |
| `model_SwinNO.json` | `SwinNO` | training_SwinNO_PDEBench.ipynb | num_windows 8 (ancien winsize=16 @128²), latent_dim 256, 2 blocs |
| `model_MSSwinNO_1stage.json` | `MultiscaleSWINNO` | idem (`name = "MSSwinNO_1stage"`) | 1 stage 16×16, enc global / dec (16,16) — voir gotcha ci-dessous |
| `model_MSSwinNO.json` | `MultiscaleSWINNO` | training_MSSwinNO_PDEBench.ipynb | 2 stages (32²→16²), model_dim [128,192,256], enc_repeats [1,2] / dec_repeats 1 |
| `model_Transolver_linear.json` | `Transolver` | training_Transolver_linear_PDEBench.ipynb | mode "linear", n_hidden 128 |
| `model_Transolver3.json` | `Transolver` | training_Transolver3_PDEBench.ipynb | mode "t3", n_hidden 256 |

**Conventions de transcription** (notebook → JSON) :
- `in_channels = input_channels × input_steps = 2 × 10 = 20` **matérialisé en 20** dans les configs
  (le JSON ne fait pas d'arithmétique) ; cohérent avec le `model_FNOvanilla.json` existant.
- `"activation": "GELU"` en string — résolu par `_resolve_activation` de `build_model` (§18).
- Tuples → listes (`modes: [32, 32]`, `grid_resolutions: [[32,32],[16,16]]`).
- **`verbose` omis** pour ITLNO/LatentGalerkin : les notebooks passent `verbose=True` au constructeur
  puis font `model.verbose = False` avant le fit ; en omettant la clé, `build_model` applique exactement
  ce comportement (silence pendant l'entraînement).
- **Training partagé** : `configs/training_PDEBench.json` *(existant)* — vérifié champ par champ contre
  les 9 notebooks (dataset, shared_params, losses DWMSE/Spectral(β=2)/Sobolev, AdamW wd 5e-4 β (0.9,0.99),
  OneCycleLR div 1e3/fdiv 1e2/pct_start 0.02, clip norm 1.0, phases prétraining/fulltraining) → **aucun
  changement nécessaire** ; un seul fichier pour tous les modèles comme demandé.

**Gotcha — `MSSwinNO_1stage` : attention par pixel au décodeur.** `dec_num_windows=[(16,16)]` sur une
grille 16×16 donne des fenêtres de **1×1** (attention auto d'un seul token = projection linéaire par
pixel, aucun mélange spatial). Vérifié dans l'historique git (`0ba79ea~1`) : l'ancienne clé
`dec_windows=(16,16)` du notebook original (entrée "OSSwinNO") était **déjà** un nombre de fenêtres par
axe (`win_h = h // nw_h`), donc le renommage `windows → num_windows` (§3) est sémantiquement fidèle —
c'est la config d'origine qui a cette propriété, pas une régression. Signalé à l'utilisateur ; conservé
tel quel (fidélité aux notebooks).

**Vérifié** (env. conda `pytorch`) :
- Les 10 configs passent `build_model` + forward + backward (grille 32², sauf MSSwinNO_1stage en 16² —
  l'entrée de MultiscaleSWINNO doit matcher `grid_resolutions[0]`). Comptages de paramètres cohérents :
   SwinNO **1.19 M** / MSSwinNO_1stage **1.37 M** (valeurs documentées §3), MSSwinNO 2 stages **3.55 M**,
   Transolver3 3.07 M, FNOvanilla **2.05 M** (5 blocs — écart volontaire au notebook), tuckerFNO 1.36 M, ITLNO 0.82 M, LatentGalerkin **0.78 M**, LNO **0.72 M**,
   Transolver_linear 1.00 M (comptages sur l'état final des configs — ajustés après la validation initiale : pe "adaptive" pour LNO/LatentGalerkin, enc_repeats [1,2] pour MSSwinNO).
- Smoke test end-to-end `python -m pynop.training.train configs/model_FNOvanilla.json <training minimal>
  --pretrain --device cpu` (1 époque, 4 sims, t∈[0,15]) : dataset split 3/1, losses + régulariseur de
  dérivée calculés, OneCycleLR (token `$total_steps`) OK, rollout val par pas (`step_1`/`step_2`),
  `last.ckpt` + configs sauvegardées + logs CSV/TB écrits dans le layout `<root>/<exp>/<phase>/<name>/`.

### 21. Intégration Aim — callback d'entraînement + import des logs existants (`pynop/training/aim_logger.py`, `import_logs.py`)

**Contexte** : demande utilisateur — remplacer TensorBoard par **Aim** (déjà installé, v3.29.1) pour
visualiser/comparer les entraînements, et pouvoir importer les runs déjà réalisés (logs CSV/TB existants)
dans la même interface.

**Fichiers créés** :
- `pynop/training/aim_logger.py` — `AimCallback(pl.Callback)` : miroir des métriques Lightning vers un run
  Aim. Import lazy de `aim` ; toute erreur Aim → warning + désactivation (l'entraînement ne crash jamais).
  Rank global 0 uniquement ; nécessite une boucle de validation (toujours présente dans le driver).
- `pynop/training/import_logs.py` — CLI :
  `python -m pynop.training.import_logs ROOT [--experiment N] [--aim-home P] [--source auto|csv|tb] [--force] [--dry-run]`.
  Découvre les run dirs (layout `lightning_logs/version_*/metrics.csv` et/ou
  `tb_logs/lightning_logs/version_*/events.*`), un run Aim par dir nommé `<phase>/<model>/<rundir>`, params
  depuis `run_info.json`/`model_config.json`. Sidecar `.aim_import.json` (hash + home) → re-run idempotent ;
  skip seulement si le run existe encore **dans le même home** (importer vers un autre home ne masque jamais
  des données déjà importées).

**Convention d'axes x (identique live et import)** — vérifiée contre les CSV réels :
- `*_step` (train) → x = global step. Le "step" du CSV == `_batches_that_stepped` == `trainer.global_step`
  au moment de `on_train_batch_end` (pas d'off-by-one).
- `val_*_step` → x = compteur **cumulatif** de batches val (0..N, ne reset pas entre époques — c'est ce que
  le CSVLogger écrit pour les lignes val) ; reproduit par un compteur dans `on_validation_batch_end`.
- `*_epoch` → x = epoch.
- Le reste (`avg_loss`, `AR_steps`, `lr`, `lr-AdamW`, `step_k`) → x = position d'enregistrement (global step).
  Les entrées "brutes" que Lightning garde en plus des variantes suffixées (`loss` à côté de `loss_step`/
  `loss_epoch`) sont **exclues** — le CSV n'a pas ces colonnes.

**Gotchas aim 3.29 découverts** :
- Le repo par défaut d'aim est **basé sur le CWD** (`.aim/` dans le dossier de lancement, ou le plus proche
  en remontant) → notre intégration default à `~/.aim` explicitement (config `"aim": {"home": ...}` /
  `--aim-home`). Voir avec `aim up --repo ~/.aim`.
- Les runs écrivent dans des **shards par run** (`<home>/.aim/meta/chunks/<hash>/`) ; l'index unifié
  (`meta/index/`) est construit par le index manager que **`aim up` démarre automatiquement**. En lecture SDK
  cross-process sans `aim up`, il faut appeler `repo._recreate_index()` (utilisé dans les tests).
- API de lecture : pas de `.params` ni `.tracked_scalars` en 3.29 → params via `run["key"]`, métriques via
  `run.get_metric(name, context=Context({})).dataframe()`. Nom d'affichage du run : `run.name = "..."`
  (persisté dans la sqlite `run_metadata.sqlite`).

**Wiring driver** (`train.py`) : `"loggers": ["csv", "aim"]` — l'entrée aim installe le callback (pas un
logger Lightning) ; section optionnelle `"aim": {"experiment", "home"}` (défauts : `output.experiment`,
`~/.aim`). Le hash du run est réécrit dans `run_info.json` après fit (`"aim_run"`). Config partagée
`configs/training_PDEBench.json` passée de `["csv","tensorboard"]` à `["csv","aim"]`.

**Fix collatéral** : le print de fin d'époque de `lightning_model.py` passe à `[Epoch k] Average: ...` — les
3 tests du commit `9d82257` attendaient ce préfixe et échouaient avant (état rouge préexistant, non lié à Aim).

**Vérifié** (env. conda `pytorch`) :
- 9 nouveaux tests (`tests/test_aim_logger.py`) : hooks du callback (sélection step/epoch, exclusion des
  `val_*` stalés en train et des doublons bruts), discovery, import CSV (règle d'axes + params + sidecar +
  `--force`), import TB — lecture back via `_recreate_index`. Suite complète : **299 passed**.
- Smoke end-to-end : entraînement TinyFNO 2 époques CPU avec `["csv","aim"]` → run nommé
  `pretraining/TinyFNO/...`, params + séries correctes dans le repo, hash dans `run_info.json`.
- Import des **runs réels** SwinNO + MSSwinNO (300 époques chacun) : 33 084 points/run, valeurs
  RMSE_epoch / val_RMSE_step / lr-AdamW identiques au CSV source (premier+dernier point), params cohérents
  (SwinNO 1.19 M / MSSwinNO 3.55 M). Sidecars de vérification supprimés des run dirs réels.

**Ajout (oct. 2026) — configs complètes en paramètres imbriqués** : demande utilisateur — les params du
modèle n'étaient pas tous visibles dans l'UI Aim (le callback live ne stockait que 8 clés plates ;
`import_logs` stockait en plus `model_params`, d'où une incohérence live/import). Désormais, **live et
import stockent les mêmes clés** :

- `build_aim_callback` reçoit `model_cfg` + `training_cfg` (dicts JSON bruts) et les stocke **verbatim**
  sous `model_config` / `training_config`, en plus des clés plates de confort (`lr`, `seed`, ...).
- `_load_params` (import) : idem — lit `model_config.json` + `training_config.json` du run dir ; la clé
  partielle `model_params` est **supprimée** (sous-ensemble strict de `model_config.params`). Run dirs sans
  ces fichiers (anciens) → simplement pas de clé correspondante.

Comportement Aim vérifié (v3.29.1, source + empirique) : `run["key"] = dict` stocke un **arbre** —
l'onglet "Parameters" du détail d'un run le rend en **arborescence dépliable** (`DictVisualizer`), et les
requêtes de recherche adressent les feuilles par chemin (`run.model_config.params.modes == 8`, via
`RunView.__getattr__` → `AimObjectProxy`). Lecture SDK : `run.get("model_config")` (dict entier) ou
`run.get(("model_config", "params"))` (chemin tuple — la clé pointée `"a.b"` ne marche **pas**).

Vérifié : suite complète **298 passed** ; smoke end-to-end TinyFNO 2 époques `["csv","aim"]` → les deux
configs lues back du repo Aim, identiques aux fichiers JSON source.

### 22. `Transolver3` — OOM dès le premier batch : diagnostic + re-vérification contre l'officiel (`pynop/models/transolver.py`, `pynop/core/blocks.py`)

**Contexte** : série d'entraînements PDEBench lancée avec les configs par défaut — `Transolver3` plante en
OOM dès le **premier batch** (aucun checkpoint, `metrics.csv` vide), alors que SwinNO passe. La grille est
128×128 (**N = 16 384 tokens**), pas 16×16 : c'est ce qui change tout.

**Diagnostic (mesure CPU, un batch complet = rollout + backward, B=5)** :
- Le nombre de forward par pas d'entraînement n'est **pas** le nombre de pas AR courants : la fenêtre est
  `T_unroll = max_AR_steps + input_steps + 1 = 21` → **toujours 11 prédictions** dans un seul graphe. Le
  curriculum AR ne change que le feedback (teacher-forcing vs AR), pas la taille du graphe ; avec
  `detach_grad_steps=40 > 11` il n'y a aucun BPTT. La mémoire par pas est donc **constante entre les
  époques** — l'OOM au step 0 de l'époque 0 (AR=2) est attendu, ce n'est pas une fuite.
- Sans checkpointing : RSS croît de **~6,7 GB par prédiction** (1,78 → 75,13 GB après 11 étapes). Par bloc :
  matrice d'assignment `w [B,H,N,M]` (168 Mo) + ses logits `[B,N,H·M]` (168 Mo) + sorties LayerNorm/MLP sur
  N tokens (~900 Mo). ~75 GB > 48 GB VRAM A6000 → OOM immédiat.
- Avec `use_checkpoint=true` : **~1,1 GB/prédiction → pic 14,8 GB** — tient dans la carte.

**Vérification contre l'officiel** (`lbruand-db/distributed-transolver3`, `PhysicsAttentionV3` +
`Transolver3Block`) : le port est fidèle au chemin standard (w par tête via `in_project_slice` orthogonale,
température clampée [0.1, 5], normalisation diagonale eps 1e-5, projections dans le domaine des M slices,
q/k/v partagés sans biais, SDPA sur les M slices, deslice + concat des têtes, pre-norm `ln_1`/`ln_2` +
résidus, MLP [Linear+act+Linear]). Deux écarts trouvés et corrigés :

1. **`out_dropout` mort** — défini mais jamais appliqué ; l'officiel applique le dropout à la sortie
   déslicée avant le résidu (`return self.out_dropout(x_out)`). Avec `dropout=0.05` en config, notre modèle
   perdait ce régularisateur (le docstring du bloc le documentait déjà — c'était le code qui manquait).
2. **Init tronquée ~43× trop petite** — `trunc_normal_(std=0.02, a=-0.04, b=0.04)` : torch interprète a/b en
   unités de σ → troncature à ±0.04σ (std effectif ≈ 4,6e-4) au lieu des ±2σ de la référence (timm
   `trunc_normal_(std=0.02)`). L'auteur visait les bornes absolues ±0.04 = ±2σ. Fix : `a=-2.0, b=2.0`.

**Note mémoire / fidélité** : l'officiel documente lui-même que le chemin standard garde `w [B,H,N,M]` en
O(N·M) par bloc ; ses optimisations mémoire sont le **tiling géométrique (Algorithme 1)** avec gradient
checkpointing par tuile et le chunking MLP — non portés ici (documenté comme « mathématiquement identiques »,
vrai pour le forward, mais ce sont précisément les solutions mémoire). Plutôt que de porter le tiling, on a
ajouté l'équivalent minimal : `Transolver(use_checkpoint=...)` enveloppe chaque bloc dans
`torch.utils.checkpoint` pendant l'entraînement (même mécanisme que le chemin tiled officiel), activé dans
`configs/model_Transolver3.json`. Coût : recompute des blocs au backward (~+60 % de temps backward mesuré en
CPU) ; inférence inchangée.

**Vérifié** : 3 nouveaux tests (`test_t3block_out_dropout_is_used`,
`test_t3block_checkpoint_matches_plain_forward_and_grads`, `test_init_trunc_normal_scale`) + suite complète
**301 passed**. Mesure CPU un batch (B=5, T_unroll=21, 128×128) : pic RSS **75,3 GB → 14,8 GB** avec
checkpointing.

⚠️ À retenir : avec LM Studio ouvert (~40 GB VRAM), même le Transolver3 checkpointé (~15–18 GB) ne tient pas —
fermer l'UI pendant les entraînements (ou baisser `batch_size`).

### 23. Dataloaders unifiés — classe de base + sous-classes par format (`pynop/dataloader/dataloader.py`, `pynop/training/train.py`, `pynop/training/eval.py`)

**Contexte** : demande utilisateur — une classe de base et des classes spécifiques héritant d'elle pour
chaque type de format (PDEBench, TheWell, ayz2, custom), afin d'unifier le traitement des loaders.
Contrainte clé : conserver les fonctionnalités du protocole PDEBench ; pour les datasets avec train/val
séparés il est impossible de faire exactement la même chose, mais il faut **accès aux IDs train/val** et
pouvoir **fixer le nombre de train samples et val samples**.

État trouvé en cours de route : `h5_dataloader.py` avait été supprimé dans le working tree (contenu déplacé
dans `dataloader.py`, `RDDataSet`→`CustomDataset`) mais `train.py:195` importait encore
`..dataloader.h5_dataloader` → **driver CLI cassé à l'import**. Corrigé.

**Formats réels inspectés sur disque** (`/run/media/jlux/SSD2/datasets/`) :

| Format | Structure | Splits natifs |
|---|---|---|
| PDEBench | groupes top-level = IDs sims, `data` `(T,H,W,C)` channels-last | ❌ → protocole shuffle+ratio |
| Custom (réaction-diffusion) | `data` `(T,H,W,2)` + `porosity` `(T,H,W,1)` ; **attribut `split` par échantillon : 400 train / 50 val** | ✅ via l'attribut |
| ayz2 (Burgers/NS/KolmFlow) | **un fichier par split** (`NS_1024.h5`=train, `NS_256.h5`=valid), groupe unique dedans ; `u` `(N,T,H,W)` + `x`,`t` + coefficients scalaires `(N,)` (Burgers : ax/ay/cx/cy/nu) **ou** champ spatial `a` `(N,H,W)` (NS) | ✅ fichiers séparés (ou groupes si ≥2 dans un fichier) |
| TheWell | `data/{train,valid,test}/` = fichiers séparés ; `t0/t1/t2_fields` + attr `n_trajectories` | ✅ fichiers séparés |

⚠️ Écart important : l'ancienne `NSH5Dataset` attendait `[split]/a` (champ spatial) — absent des fichiers
Burgers (qui ont des coefficients scalaires), présent dans les fichiers NS. La version standalone utilisée
(`datasets/NSH5Dataset.py`) ne lisait que `u`. Le nouveau loader gère **les deux sources de conditionnement**.

**Design** :
- **`TemporalWindowDataset`** (base) : validation params, `_prepare_transform`, génération des fenêtres —
  boucle **bit-identique** à l'ancienne PDEBench (reproductibilité), `__len__`, template `__getitem__` →
  `(fields, t0)` ou `(fields, t0, cond)`, handle h5py lazy par worker. Hooks abstraits :
  `_discover_sample_ids()`, `_sample_lengths(ids)`, `_read_range(sid,t0,t1) -> (T,C,H,W)`,
  `_load_to_ram()` (no-op défaut), `_extra_output(sid)` (cond statique, défaut None). Méthodes publiques
  `load_trajectory(sid,min_id,max_id)` et `load_conditioning(sid)` — **une seule voie de lecture** pour
  train ET eval. Classmethod `list_splits(path) -> {nom: [ids]}` par format.
- **Sous-classes** : `PDEBenchDataSet` (signature inchangée), `CustomDataset` (+assert cohérence temporelle
  data/porosity conservée), `Ayz2Dataset` (**renommée sans alias**, choix utilisateur ; `split=None` → auto si
  groupe unique, sinon erreur listant les groupes ; coefficients scalaires auto-détectés = datasets 1D de
  longueur N hors `{u,x,t}` ; champ `a` `(N,H,W)/(N,C,H,W)` toujours renvoyé si présent ; cond = concat des
  canaux : `a` d'abord puis un champ constant par coefficient ; PDEs 1D `u (N,T,X)` → embed `(T,1,1,X)`),
  `TheWellDataSet` (+`indexes`, +shift/scale — absents avant ; `-seed` param mort supprimé ; crop RAM
  `[min_id,max_id]` conservé avec offset absolu), `npyPDEDataset` (RAM-only, binning temporel).
- **Protocole de split unifié** `resolve_split_ids(ds_cfg, phase_cfg)` (dans le module dataloader) :
  priorité (1) `train_ids`/`val_ids` explicites ; (2) splits natifs — fichiers séparés (`path`+`val_path`),
  groupes HDF5, attribut `split` — pools tronquées par `n_train_samples`/`n_val_samples` puis `n_samples` de
  la phase sur le pool train **dans l'ordre fichier stable** (nesting 2 phases préservé) ; (3) sinon protocole
  PDEBench (shuffle seedé + `n_samples` + `split_ratio`) — **bit-identique** à l'ancien driver. Retour structuré :
  `train/val {path, group, ids}` + `train_pool_order` (pool complet pré-troncature ; ordre shuffle pour le cas
  protocole → compat pool inutilisé de eval) + `source`.
- **`build_dataloaders(ds_cfg, phase_cfg, input_steps)`** déplacé de train.py dans le module dataloader :
  registry type→classe (`DATASET_REGISTRY`, alias `get_dataset_class`), instanciation par split (kwargs
  format-specifics : `split=`/`coefficients=` pour ayz2, `fields_list=` pour thewell), DataLoaders identiques à
  l'ancien driver. `train.py` garde `build_pdebench_dataloaders` comme alias déprécié.

**Intégration train/eval** :
- `run_info.json` : clés plates `train_ids`/`val_ids` conservées + `dataset.type` et `dataset.val_path`
  ajoutés (additif — `import_logs` non affecté). IDs de fichiers différents = **namespaces distincts** : pas de
  comparaison d'overlap entre fichiers (ayz2 train `0..7` vs val `0..256`).
- `eval.py` : `select_eval_ids` réécrit sur `resolve_split_ids` (supprime la copie du protocole) ;
  **`test_path` explicite** dans la config dataset → `--split test` lit ce fichier directement (TheWell
  `data/test/`, disjoint de train/val par construction — exigence utilisateur), sinon pool inutilisé comme avant.
  Lecture des trajectoires via une instance disk-mode de la classe du format (`_make_reader`) au lieu de h5py en
  direct ; **le cond est maintenant renvoyé au rollout** (`load_conditioning` → `_rollout(cond=...)`) — avant,
  eval passait `cond=None` systématiquement : métriques silencieusement fausses pour les modèles entraînés avec
  conditionnement (FNO `cond_dim=D`).

**Vérifié** :
- Protocole PDEBench **bit-identique** sur le vrai fichier `133017.hdf5` (n_samples ∈ {40, 400, None}) + ordre du
  pool inutilisé identique (compat eval).
- ayz2 sur vrais fichiers : NS_1024/NS_256 (fichiers séparés, `a` → cond `(1,H,W)`), Burgers_1024 (coefficients →
  cond `(5,H,W)`, valeurs vérifiées contre le fichier), RAM==disk, `load_trajectory`, indices hors plage → warning +
  pas de fenêtre (pas de crash HDF5 opaque), auto-split, erreurs explicites.
- Custom : splits natifs par attribut (400/50), caps, concat data+porosity = 3 canaux, RAM==disk.
- TheWell : protocole single-file, concat A+B, `fields_list`, crop RAM avec index absolus, hors plage.
- Smoke end-to-end réel : entraînement 1 époque FNO(`cond_dim=5`) sur Burgers_1024 (train) + validation sur
  Burgers_256 (fichier val séparé), puis eval `--split val` : rollout complet avec cond, résultats écrits.
- Tests : **36 nouveaux** dans `tests/test_dataloader.py` (fenêtres vs boucle legacy, normalisation scalaire/par
  canal, RAM==disk par format, protocole vs algorithme legacy verbatim, splits natifs/caps/explicites, erreurs) +
  ajustements de `test_train_cli.py` / `test_eval_cli.py` (rejet des types **inconnus** au lieu de « tout sauf
  pdebench », signatures reader). Suite complète : **337 passed**.

⚠️ À retenir : les configs dataset sont volatiles (l'utilisateur teste des formats différents) — la section
`"dataset"` du TrainingConfig accepte désormais `type/path/val_path/test_path/batch_size/num_workers/load_in_ram/
shift/scale/random_seed/split_ratio/n_train_samples/n_val_samples/train_ids/val_ids/split/val_split` + extras
format (`fields_list`, `coefficients`). Ne pas « corriger » une config ayz2 qui pointe vers des fichiers séparés :
c'est le layout réel du dataset.

### 24. Package `pynop/eval` — déplacement du driver d'évaluation + visualisation interactive (`pynop/eval/`, `notebooks/interactive_error_viz.ipynb`)

**Contexte** : demande utilisateur (nov. 2026) — intégrer `plot_interactive` de
`notebooks/utils.py` dans le module sous la forme d'un fichier `visualisation.py`, avec échelle des
erreurs configurable (**fixe par défaut = min/max de l'erreur**, ou **adaptative**) et échelle des data
indépendante (également fixe/adaptive) ; créer un dossier `eval` contenant à la fois `eval.py` et
`visualisation.py` ; puis un notebook pour visualiser les erreurs en conservant le côté interactif,
testé sur le modèle SwinNOx4 (`/run/media/jlux/SSD2/PDETraining/PDEBENCH/pretraining/SwinNOx4`) avec le
dataset PDEBench `2d_reaction_diffusion` (`133017.hdf5`).

**Package `pynop/eval`** :
- `pynop/training/eval.py` → **`pynop/eval/eval.py`** (git mv) : imports relatifs mis à jour
  (`..training.lightning_model/metrics/train`), shim d'exécution directe avec `__package__ = "pynop.eval"`,
  docstrings/usage mis à jour. Entrées : `python -m pynop.eval.eval ...` et entry point
  `pynop-eval = "pynop.eval.eval:main"` (pyproject). ⚠️ Le warning runpy « found in sys.modules after import
  of package » sur `-m pkg.module` est **pré-existant** (le star-import du `__init__` charge le module avant
  l'exécution) — comportement identique à l'ancienne location, pas une régression.
- **Shim déprécié** à l'ancienne location (`pynop/training/eval.py`) : re-export de l'API publique + des
  helpers utilisés par tests/notebooks (`build_eval_module`, `scan_trajectories`, `_make_reader`,
  `_group_by_length`) ; `python -m pynop.training.eval` et l'exécution directe continuent de fonctionner.
- `__init__.py` : star-imports driver + visualisation ; `build_eval_module`/`scan_trajectories` ajoutés au
  `__all__` du driver (API semi-publique utilisée par le notebook).

**`visualisation.py` — `plot_interactive` corrigée et améliorée** :
- **Échelles de couleur indépendantes par panneau** (défaut de l'original) : la version notebook empilait
  GT/Pred/erreur dans un seul `px.imshow` → une seule gamme partagée ; comme erreur ≪ data, le panneau
  d'erreur était quasi uniformément sombre. Maintenant 3 `go.Heatmap` via `make_subplots(1×3)`, chacun avec
  sa colorbar : Viridis pour GT/Pred (échelle **data** commune), Reds pour l'erreur (échelle **error**).
- Modes d'échelle par quantité, indépendants : `"fixed"` (défaut — une gamme sur tous les pas ; défaut =
  min/max de la quantité affichée sur tous les pas) ou `"adaptive"` (auto par frame) ; overrides explicites
  `data_vmin/data_vmax` et `error_vmin/error_vmax`.
- **Colorbars sans superposition** (demande utilisateur, 2 itérations) : GT/Pred partagent une **seule**
  colorbar data (tracé GT `showscale=False`, la colorbar est portée par le panneau Prediction) ; l'erreur
  garde sa propre. Layout final : *GT | Pred | colorbar data | Error | colorbar error*. ⚠️ **Pitfall plotly.js**
  (vérifié par rendu kaleido, pas seulement par inspection JSON) : les colorbars de **tous** les tracés des
  subplots sont placées par défaut au **même** position paper (près du bord droit, x≈0.95-0.97) — elles se
  superposent entre elles ET recouvrent le dernier panneau ; retirer la colorbar GT ne suffit pas. Solution :
  domaines de panneaux explicites (`xaxis[23].domain` = [0,.25]/[.29,.54]/[.64,.89] — les colonnes par défaut
  finissent à x=1.0, sans place pour une colorbar à droite) + positions paper explicites des colorbars
  (`colorbar=dict(x=0.55/0.90, xanchor="left")` dans leurs zones réservées) + annotations de titres re-centrées
  sur les nouveaux domaines (make_subplots les centre sur les colonnes par défaut). ⚠️ Le flag `showscale` et
  la spec complète `colorbar` doivent être répétés **sur chaque frame** comme les bornes (remplacement des
  traces de base à l'affichage d'un frame).
- Bugs de l'original corrigés : le titre du layout initial imprimait la MAE du **dernier** pas au pas 0
  (`current_mae` = variable de boucle) ; facet titles via `make_subplots(subplot_titles=...)` au lieu du
  patch d'annotations par index (fragile avec wrap) ; la figure est **retournée** sans `.show()` auto
  (idiome plotly, testable — rendu automatique en notebook).
- Entrées : torch/np, `(T,C,H,W)` ou `(T,H,W)` ; validation stricte (shapes → `ValueError`, canal →
  `IndexError`) ; `step_labels` optionnel pour l'heure absolue dans les titres.
- **Pitfalls plotly 7.x** (env. à 7.1) : `Figure.add_frame(s)` supprimé → assignation
  `fig.frames = [...]` ; frames non auto-nommées à l'assignation → `name=str(i)` explicite ; bouton play via
  `method="animate"` (`args=[None, {"frame": {...}, "fromcurrent": True}]`, pause `["stop"]`) — `"extend"`
  n'est plus une méthode valide.
- **Slider de scrubbing** (demande utilisateur) : l'original `px.imshow(animation_frame=...)` générait un
  slider draggable automatiquement ; la construction manuelle des frames ne le fait **pas** → ajouté via
  `layout.sliders=[dict(steps=[...])]`, un step par frame (`method="animate"`,
  `args=[[name], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]`), label = index ou
  `step_labels[i]`. Le titre de chaque frame (RMSE/MAE/nRMSE du pas) se met à jour au scrub comme au play.
- ⚠️ **Critique** : à l'affichage d'un frame, Plotly *remplace* les traces de base par celles du frame — un
  attribut absent sur le frame retombe sur la valeur par défaut, PAS sur la trace de base → zmin/zmax sont
  répétés **sur chaque frame** (None = adaptatif).
- `compute_step_errors(pred, gt, channel_idx)` → RMSE/MAE/**nRMSE (relative L2)** par pas + champ d'erreur
  (réutilisé par le notebook pour les courbes ; même définition de nRMSE que §19).
- Plotly = dépendance **optionnelle** (`[project.optional-dependencies] viz = ["plotly>=5.0"]`), importée
  paresseusement dans les fonctions → `import pynop` fonctionne sans plotly.

**Notebook `notebooks/interactive_error_viz.ipynb`** :
- Charge le run dir (détection auto du sous-dossier `10steps_*`, lecture de `model_config.json` /
  `training_config.json` / `run_info.json`) → `build_eval_module` + `_load_weights_only` ; phase prise dans
  `run_info["phase"]`. Pointable sur n'importe quel run en changeant `RUN_DIR`.
- Trajectoires = **split val du run** (`run_info["val_ids"]`, disjoint de train par construction), lues via le
  dataloader unifié (disk mode, crop `[min_id, max_id]` de la phase). ⚠️ `sample_lengths` donne la longueur
  **totale** — il faut appliquer le crop phase soi-même pour afficher la bonne longueur effective.
- `rollout(sid)` = protocole eval (§19) : `_rollout(training=False, store_fields=True)`, B=1 ; la k-ième
  prédiction cible le frame `min_id + input_steps + k`. ⚠️ `store_fields` stocke des listes de `(B,C,H,W)` —
  après `torch.stack` le batch est en dim **1** (pas 0) : reshape explicite, pas `.squeeze(0)`.
- Courbes RMSE/MAE/nRMSE par pas et canal (matplotlib log, **titres de sous-plots** RMSE/MAE/nRMSE) +
  figure interactive (`plot_interactive`) + explorateur ipywidgets (dropdowns simulation/canal/data_scale/
  error_scale, rollouts mis en cache). L'explorateur n'affiche que la figure interactive à chaque changement
  (les courbes ne sont pas redessinées « en même temps » — demande utilisateur) ; les courbes restent dans
  leur cellule dédiée pour la simulation par défaut.
- **Redessin in-place de l'explorateur** (demande utilisateur : les figures ne devaient plus s'empiler sous
  les contrôles à chaque changement de simulation) : `clear_output(wait=True)` + re-display des contrôles et
  de la figure — le widget ipywidgets est un objet en mémoire, il survit au clear et se redessine tel quel.
  Un `Label` de statut (« Rolling out simulation X ... ») affiche la progression pendant le rollout (display
  avant le blocage). ⚠️ L'alternative `ipywidgets.Output` n'est **pas** persistée en exécution headless
  (nbconvert) — le buffer vit côté frontend ; clear_output + display direct est capturé statiquement
  (état final = contrôles + dernière figure), ce que l'on a vérifié.

**Vérifié** (env. conda `pytorch`, torch 2.14 / plotly 7.1) :
- `tests/test_visualisation.py` : **23 tests** (structure 3 panneaux + frames, échelles fixed/adaptive par
  panneau et indépendance data/erreur, bornes explicites, propagation des bounds aux frames, régression du
  titre pas 0, erreurs de validation, **slider de scrubbing** — un step par frame, labels index ou temps,
  **colorbar data unique sur Prediction + colorbar erreur dédiée**, flags `showscale` portés sur les frames)
  — tous OK.
- `tests/test_eval_cli.py` re-pointé sur `pynop.eval.eval` : **25/25 OK** (le driver déplacé est intact).
- Notebook exécuté de bout en bout (`jupyter nbconvert --execute`) : SwinNOx4 (SwinNO 2.25 M params,
  `last.ckpt`) sur PDEBench `133017.hdf5` — phase pretraining t∈[0,50), 4 sims val × 40 prédictions ; RMSE
  moyen ch0 = 4.9e-4 / ch1 = 1.8e-4 ; figures plotly à 40 frames **avec slider (40 steps)** et colorbars
  non superposées + courbes sauvegardées dans le notebook (~22 MB) ; cellule explorateur capturée statiquement
  avec contrôles + **une seule** figure (redessin in-place vérifié).
- Position des colorbars vérifiée par **rendu kaleido** (`fig.write_image` + détection des pixels marqueurs
  en haut de palette Viridis/Reds) : colorbar data à x≈0.56 (entre Pred et Error), colorbar erreur à
  x≈0.90 (à droite du panneau Error, qui finit à 0.89) — aucune superposition. ⚠️ L'inspection JSON seule ne
  suffit pas : les positions par défaut de plotly.js ne sont résolues que côté JS.


### 25. ITLNO — régularisation d'orthogonalité de la base annelée (`pynop/models/LNO.py`, `pynop/training/lightning_model.py`, `pynop/core/utils.py`)

**Contexte** : les bases apprises de la transformée intégrale d'ITLNO ne sont pas orthogonales
(grammatrice `KᵀK` loin de l'identité) → conditionnement dégradé de la projection/reconstruction.
Objectif de session : forcer l'orthogonalité **par loss dédiée** (pas par re-orthonormalisation dure
dans le forward — QR/Newton-Schulz, option §6, reportée), avec un **poids annelé** (0 → λ_max) pour ne
pas déstabiliser le début d'entraînement. Arbitrage utilisateur : **setup A uniquement** — loss ortho sur
l'architecture actuelle (noyau généré par MLP) ; la variante à noyau explicite `K(N,M)` + init PCA est
reportée (les briques sont posées, voir ci-dessous).

- **Bug bloquant corrigé en entrée de session** : la ligne `xhat = torch.einsum("bnc,bnm->bmc", x, kernel)`
  (la transformée intégrale elle-même) avait été supprimée dans l'arbre de travail → `NameError` au premier
  forward. Restaurée.
- **`ITLNO.last_kernel`** : le noyau *effectif* (post-norm / post-mixing, forme `(B, H·W, m1·m2)`, avec
  graphe) est mis en cache dans `forward` — sortie latérale consommée par la régularisation et l'inspection.
  Pas de changement du contrat de retour de `forward`. L'attribut est **déclaré à None dans `__init__`** :
  c'est ce qui permet au wrapper Lightning de détecter les modèles « exposant un noyau » à la construction
  (`hasattr`) plutôt qu'à chaque pas d'entraînement.
- **Losses ortho** (`pynop/core/loss.py`, ajoutées hors session puis validées ici) :
  - `orthogonality_loss(K)` = `||KᵀK − I_M||²_F` moyenné sur le batch (somme sur les entrées de la Gram,
    moyenne sur B) ;
  - `orthogonality_loss_soft(K, λ_diag, λ_offdiag)` : mêmes termes mais **moyennes séparées** — diagonale
    (norme unitaire) sur M slots, hors-diagonale (orthogonalité) sur M(M−1) slots. ⚠️ Les deux normalisations
    diffèrent : `hard ≠ soft(1, 1)` (vérifié par tests à valeurs exactes).
- **Intégration Lightning — extension de la classe existante** (arbitrage utilisateur : pas de sous-classe
  dédiée) : le terme ortho est un « régularisateur auxiliaire à poids annelé », même pattern que
  `derivative_loss_weight`. Protocole minimal côté modèle : attribut `last_kernel` ; tout modèle qui l'expose
  en bénéficie.
  - **Nouveaux champs `TrainingConfig`** (désactivés par défaut → configs existantes inchangées) :
    `ortho_loss_weight` (λ_max, 0 = désactivé), `ortho_warmup_epochs` (rampe linéaire),
    `ortho_loss_type` (`"hard"`/`"soft"`, défaut `"soft"`), `ortho_lambda_diag` (défaut **0.0**),
    `ortho_lambda_offdiag` (défaut 1.0).
  - **Schedule** `_ortho_weight(epoch)` : λ(0) = **0 exactement**, λ(e) = λ_max·min(e/(W−1), 1), constant
    après l'époque W−1 ; W ≤ 1 → poids constant dès l'époque 0. (Semaine par phase — les époques repartent de
    0 en `fulltraining`.)
  - **Application** : dans `training_step`, une fois par batch sur le noyau du dernier forward, **sans
    pondération temporelle** γ^k (propriété de la base, pas d'une prédiction) ; ajouté au total après
    `_finalize` (donc non divisé par le nombre de prédictions). Loggé : `ortho_loss` (contribution pondérée)
    + `ortho_raw` (déviation brute, indépendante du poids annelé). En validation : `val_ortho_loss` brut,
    sans impact sur `val_loss`. Détection de la capacité **à la construction du wrapper** :
    `_ortho_enabled = (weight > 0) AND hasattr(model, "last_kernel")` — modèle sans noyau + ortho activé →
    `UserWarning` à l'init (pas par pas), terme ignoré.
  - **Plumbing** : clés dans `shared_params` de la config d'entraînement (`build_training_config`).
- **Choix du défaut `λ_diag = 0`** : avec `transform_normalization="mode"` (défaut ITLNO), le forward divise
  chaque mode par sa norme L2 → la diagonale de la Gram *effective* est forcée à 1 par construction ; seule
  l'orthogonalité inter-modes porte de l'information. Avec `"glob"`, remettre `ortho_lambda_diag = 1`.
- **`init_kernel_from_data(x, M)`** (`pynop/core/utils.py`) — brique pour la variante explicite (reportée) :
  SVD de la matrice données aplatie (lignes = N points spatiaux, colonnes = échantillons×canaux), retour des
  **M premiers vecteurs singuliers gauches** `U[:, :M]` (N, M) à colonnes orthonormales = composantes
  principales *spatiales* ; complétion aléatoire dans le noyau si M > rang. ⚠️ Le snippet d'origine renvoyait
  `Vt[:M].T` — vecteurs singuliers **droits**, forme (B·C, M), dans l'espace échantillon-canal et non spatial
  (vérifié numériquement : alignement 1.0 entre `U[:, :M]` de Xᵀ et les vecteurs droits de X).
- **Vérifié** (env. conda `pytorch`) :
  - `tests/test_ortho_regularization.py` : **20 tests** — math exactes des deux losses (colonne échelonnée →
    9.0 en hard ; shear α=0.5 → 0.5625 ; tilt renormalisé β=1 → termes séparés), schedule (λ(0)=0, linéarité,
    plateau, désactivation), `last_kernel` ITLNO (forme `(B, H·W, M)`, indépendant du signal en mode linéaire /
    dépendant en mode non-linéaire, gradients sur trunk/branch generators), intégration step (total = base +
    λ(e)·raw à 1e-5 près, warning sans noyau, `val_ortho_loss` loggé, zéro effet quand désactivé), init PCA
    (orthonormalité, capture d'énergie > base aléatoire sur données de rang faible, complétion M > rang,
    erreurs) — tous OK.
  - Suite complète : **380 tests** passés (aucune régression).
  - Smoke Trainer réel (ITLNO `linear_kernel=False`, 3 époques, warmup 3) : schedule [0.0, 0.5, 1.0],
    `ortho_loss`/`ortho_raw`/`val_ortho_loss` dans les métriques, fit terminé ; déviation Gram initiale ~10
    (justifie l'annelage depuis 0).

**Prochaine étape naturelle (reportée)** : variante à noyau explicite `K(N,M)` apprenable dans ITLNO
(flag `explicit_kernel` + `grid_size`, paramètre alloué au build pour rester dans l'optimizer) initialisé par
`init_kernel_from_data` depuis quelques batches du train loader (dans `setup(stage="fit")`, avec garde anti-
resume via `trainer.ckpt_path`) — le « setup B » discuté en session ; coût à garder en tête : sur grille
128×128, M=256 → ~16,7 M params (~67 Mo) contre ~0,1 M pour les générateurs MLP (perte d'invariance de
résolution).

### 26. ITLNO — loss ortho **sampled** : vérification + câblage entraînement + config (`pynop/core/loss.py`, `pynop/training/lightning_model.py`, `pynop/training/train.py`, `configs/`)

**Contexte** : l'utilisateur a ajouté `orthogonality_loss_sampled` (estimation de la Gram sur un sous-ensemble
de lignes) pour accélérer le calcul, lourd en O(N·M²). Tâche : vérifier l'implémentation et sa compatibilité
avec l'entraînement d'ITLNO, puis écrire une config d'entraînement dédiée.

- **Vérification mathématique** — le rescaling `N / n_samples` rend la Gram échantillonnée un estimateur
  **non biaisé** de la Gram complète (chaque ligne entre avec probabilité s/N) ; vérifié statistiquement
  (erreur relative de Frobenius < 5 % sur 200 tirages). La loss elle-même a un **plancher positif
  irréductible** : E[L_s] = L_full + Σ_slots Var(Ĝ_slot) > 0, d'ordre M²·N/s — près de la convergence (slots
  hors-diagonaux ≈ 0) le bruit domine et la loss sampled plafonne au-dessus de 0 ; `n_samples` plus grand →
  plancher ∝ 1/√s. ⚠️ Piège identifié : l'orthogonalité d'une base aléatoire ne se préserve **pas** sous
  restriction aux lignes (la cancellation porte sur la somme complète) — seul un support disjoint des colonnes
  donne un zéro exact (test dédié).
- **Bug corrigé** : sans clamp, `n_samples > N` → `randperm(N)[:s]` ne renvoie que N lignes mais le rescaling
  reste N/s ≠ 1 → Gram sous-estimée (ex. grille 16×16 avec s=1024 : facteur 0,25). Maintenant
  `s = min(n_samples, N)` (+ validation `n_samples ≥ 1`) ; avec s ≥ N la loss sampled est **exactement** la
  loss hard complète (testé).
- **Gap de compatibilité corrigé** : (a) le wrapper ne dispatchait que `"hard"`/`"soft"` → la loss sampled
  était **inaccessible depuis une config** ; ajout du type `"sampled"` + champ `TrainingConfig.ortho_n_samples`
  (défaut 1024) + clé `shared_params.ortho_n_samples` dans `build_training_config`. (b) La fonction n'avait pas
  de pondération diag/hors-diag : avec `transform_normalization="mode"` (défaut ITLNO), la diagonale de la Gram
  *effective* est forcée à 1 par le `/d` du forward — pénaliser `(d_i² − 1)²` sur le noyau brut poussait les
  normes des modes vers 1 et combattait l'architecture (mesuré à l'init : normes² ≈ 1,4e4 → loss hard 2,3e12
  dominée par la diagonale). Ajout de `lambda_diag`/`lambda_offdiag` (défauts 1.0/1.0 = comportement d'origine ;
  poids égaux → réduction « hard », distinctes → moyennes séparées comme `soft`).
- **Mesures à l'échelle production** (ITLNO `model_ITLNO.json`, grille PDEBench 128×128 → N=16384, M=256, B=4) :
  - Timing du terme ortho (forward seul) : full hard 5,4 ms / full soft(0,1) 5,9 ms vs **sampled s=1024 : 1,4 ms**
    (~4×) ; sampled fwd+bwd (`create_graph`) 10,6 ms. Le terme est calculé une fois par batch (pas par pas AR).
  - Bruit de l'estimateur off-diag seul : full = 2,7e7 vs sampled s=1024 mean 2,72e7 / std 4,5e5 → **~1,7 % relatif**.
  - Calibration λ_max : loss de tâche de base à l'init ≈ 2,1e7 (données aléatoires) vs raw off-diag ≈ 3,4e7 →
    `ortho_loss_weight = 1e-2` donne une contribution au poids plein ≈ 3,4e5 (~1–2 % de la loss initiale), qui
    s'éteint avec l'orthogonalisation ; warmup 50 époques (rampe depuis exactement 0 — vérifiée : e0=0, e10=2,04e-3,
    e49=1e-2, plateau).
- **Config** : `configs/training_ITLNO_ortho_sampled.json` = protocole PDEBench inchangé + dans `shared_params` :
  `ortho_loss_type="sampled"`, `ortho_n_samples=1024`, `ortho_lambda_diag=0.0` (normalisation `"mode"`),
  `ortho_lambda_offdiag=1.0`, `ortho_loss_weight=1e-2`, `ortho_warmup_epochs=50`. Usage :
  `python -m pynop.training.train configs/model_ITLNO.json configs/training_ITLNO_ortho_sampled.json [--pretrain]`.
- **Vérifié** (env. conda `pytorch`) :
  - `tests/test_ortho_regularization.py` étendu → **29 tests** (nouveaux : égalité exacte sampled=full pour s ≥ N,
    zéro off-diag sur colonnes à supports disjoints + plancher positif sur base orthonormale aléatoire, non-biaisance
    de la Gram + bruit décroissant en n, validation `n_samples`, flux de gradients, intégration `training_step` type
    sampled (loss finie + gradients), contribution exacte total = base + λ(e)·raw avec tirage déterministe, plumbing
    config). Suite complète : **389 tests** passés.
  - E2E via le chemin driver réel (`build_model`/`build_losses`/`build_training_config` sur les JSON ci-dessus) :
    `training_step` finie à l'époque 0 (poids 0) et mi-warmup, backward avec gradients finis sur **tous** les params,
    pas d'optimizer OK.

### 27. ITLNO — revue de design : RoPE latent, conditionnement global du kernel, normalisation symétrique (`pynop/models/LNO.py`, `configs/`)

**Contexte** : session de revue des 3 points soulevés par l'utilisateur sur ITLNO :
(1) pertinence de l'intégration de l'input dans le kernel (et alternatives : hypernetwork, attention),
(2) cohérence des normalisations avec la loss d'orthogonalité, (3) RoPE dans les blocs d'attention latents.
Toutes les affirmations ci-dessous sont **mesurées** à l'échelle production (`model_ITLNO.json`,
grille 128×128 → N=16384, M=256, B=4) avant arbitrage.

#### Q3 — RoPE dans les blocs d'attention latents (implémenté)

- Nouveau paramètre `latent_rope: bool = True` (+ `latent_rope_kwargs`, pass-through vers
  `AdaptiveRoPE2D`). Chaque `TransformerBlock` latent porte un `AdaptiveRoPE2D` piloté par les
  **coordonnées absolues de la grille des modes m1×m2** (forme 4-D `(B, m1, m2, 2)` → grilles non
  carrées non ambiguës pour la bande Nyquist). Le PE additif `latent_pe` n'est plus ajouté.
- `latent_rope=False` restaure le chemin legacy (PE additif MLP) — runs passés reproductibles via
  config ; aucun changement dans `train.py` (`build_model` passe les kwargs tels quels).
- Justification : le PE latent additif (§6) cassait l'invariance par permutation des M modes ; RoPE
  résout le même problème (relatif, dans q/k) sans paramètre supplémentaire.

#### Q1 — Intégration de l'input dans le kernel : mesures + arbitrage utilisateur

**Mesures à l'init (même seed)** — le mixing point par point (`linear_kernel=False`) **dégrade la
base** : offdiag/diag de KᵀK 0.288 vs 0.149 (trunk seul) ; énergie du mode dominant 44,8 % vs 20,8 % ;
95 % d'énergie dans 77 modes vs 94/256. Cause : `kernel_mixing` = MLP 1 couche avec bottleneck
`mlp_dim=128 < M=256` — trunk et branch partagent le même code 128-d → colonnes fortement corrélées.
Conséquences en cascade mesurées : xhat amplifié ~40× à l'init (colonnes alignées sur les directions
porteuses d'énergie du signal), overshoot de sortie ~1700× (absorbable par `it_scale_inverse`, mais
point de départ mal conditionné) ; la loss ortho doit combattre cette pente structurelle dès l'époque 0.

**Arbitrage utilisateur** : `linear_kernel=True` **par défaut** + conditionnement du générateur de base
par un « hypernetwork » quand le kernel est linéaire.

**Implémentation — conditionnement global par contexte (`kernel_context: bool = True`)** :
- Mécanisme retenu (et pourquoi pas une génération littérale de poids) : `c = context_mlp(mean-pool(x lifté + cond))`
  concaténée au PE de chaque point avant le trunk generator → K(n,m) = TrunkMLP([PE(n); c]). C'est un
  conditionnement « hypernetwork-style » (la base s'adapte à l'état **global** du champ, pas aux valeurs
  point par point — aucun terme quadratique). Une génération littérale de poids H(c) → W(trunk) aurait coûté
  **+6–13 M params** (~5–10× le modèle entier : la couche finale du hypernet sort in·h + h·M ≈ 49k valeurs),
  serait moins expressive qu'un conditionnement d'entrée pour un générateur multi-couches, et casserait
  `orthogonal_init` (les poids générés ne sont plus initialisables à la construction). Coût réel : ~100 k
  params supplémentaires.
- `kernel_context` est forcé à False pour `basis_mode="cheb"` (base fixe de coordonnées, pas de MLP).
- Mode linéaire sans contexte : le générateur s'évalue **une fois** sur l'input batch-1 puis broadcast
  (pas de travail par échantillon) ; avec contexte : évaluation plein batch (base par échantillon).
- Mesures après changement : dépendance au contexte vérifiée (kernel change d'~100 % quand la moyenne
  globale du champ est décalée), gradients non nuls sur `context_mlp`, cheb ignoré proprement.

**⚠️ Plafond de rang structurel (fait nouveau, à garder en tête)** : un générateur MLP de hidden dim h
produit M fonctions dans un espace de dimension ≤ h+1 (les colonnes sont combinaisons linéaires des h
activations cachées + constante). Avec `mlp_dim=128 < M=256`, **la loss d'orthogonalité ne peut jamais
atteindre 0** — plancher irréductible (mesuré : 95 % de l'énergie du kernel dans ~66–94 modes à l'init).
Remède si on veut un target atteignable : `mlp_dim ≥ M` dans la config (coût paramétrique négligeable,
~+100 k params) — non appliqué ici (config volatile, décision utilisateur).

#### Q2 — Normalisations & cohérence avec la loss ortho : mesures + fix complet

**Mesures à l'init (ancien design)** : normes par mode d[m] cv=0.27 ; xhat rms 41 vs input lifté 1.0 ;
sortie ~1700× trop grande (`it_scale_inverse`=1.0 arbitraire — il faudrait ≈6e-4) ; **dégénérescence
d'échelle vérifiée exactement** : K→αK et s→s/α laisse la sortie invariante (la loss de tâche ne voit pas
l'échelle absolue du kernel). Incohérences : (a) asymétrie forward (/d par mode) vs inverse (K brut × 1
scalaire global) → gains par mode non contrôlés ; (b) loss ortho sur K **brut** dont la magnitude dépend de
l'échelle (degré de liberté mou via (a)) → le λ_max calibré à l'init dérive pendant l'entraînement.

**Fix implémenté** :
1. `kernel_norm` (RMSNorm sur M) appliqué au kernel **final** (post-mixing) — jauge row-RMS=1 qui fixe
   l'échelle absolue du générateur (retire la dégénérescence côté générateurs). Côté effet : en mode
   non-linéaire, le trunk n'est plus pré-normalisé avant mixing → il entre à échelle comparable au branch
   (avant, ses éléments ~O(1/√M) étaient structurellement étouffés par le branch O(1)).
2. φ = K/d calculé une fois et utilisé dans les **deux** transformées (forward ET inverse). La transformée
   est toujours une projection pondérée propre quelle que soit l'orthogonalité ; `it_scale_inverse`
   redevient un gain global bien défini (s=1 ↔ projection orthogonale si la base est orthonormale) — init
   1.0 a enfin un sens.
3. `last_kernel = φ` (colonnes unitaires, post-jauge) → la loss ortho devient **invariante d'échelle** ;
   λ_diag=0 reste correct (diagonale exactement 1 par construction).
4. `transform_normalization` : « mode » = comportement intégré (φᵀx) ; « glob » = facteur N^e apprenable
   **en plus** des colonnes unitaires (sémantique changée — documenté dans le docstring).

**Recalibration λ_max** (critère §26 : contribution au poids plein ≈ 1–3 % de la loss de tâche initiale,
mesurée via le chemin driver réel sur données aléatoires) : base task loss à l'init = **1.9e6** (vs 2.1e7
en ancien design — le conditionnement est bien meilleur), ortho_raw sampled(s=1024) = **0.253** →
`ortho_loss_weight` : 1e-2 → **1e5** (contribution ≈ 2.5e4 ≈ 1,3 %). Warmup 50 époques inchangé.

#### Configs modifiés

- `configs/model_ITLNO.json` : `"linear_kernel": true` (était false) + `"kernel_context": true` explicite
  — nouveau design de référence ITLNO PDEBench.
- `configs/training_ITLNO_ortho_sampled.json` : `ortho_loss_weight = 1e5` (recalibré, cf. ci-dessus).

#### Vérifié (env. conda `pytorch`)

- Smoke tous les combos de configs (linear/non-linear × ctx on/off × cheb × cond_dim × glob × rope/legacy)
  → forward+backward finis, pas de param mort hors `branch_generator`/`cond_embedding` attendus.
- Colonnes unitaires : ‖K_m‖ = 1 ± 1e-6 ; Gram diag = 1 exact ; offdiag |mean| ≈ 0.27 (quantité
  invariante d'échelle).
- E2E production-scale via le chemin driver réel (`build_model`/`build_losses`/`build_training_config`) :
  `training_step` finie à l'époque 0 et mi-warmup (ortho active), backward → gradients finis sur tous les
  params vivants, `context_mlp` non nul.
- Tests : `TestITLNOLatentRoPE` (7 tests) dans `tests/test_attention_ops.py` + 3 nouveaux tests kernel dans
  `tests/test_ortho_regularization.py` (colonnes unitaires, conditionnement contexte, cheb ignore le flag) ;
  `test_itlno_caches_last_kernel_linear_mode` mis à jour (indépendance au signal désormais avec
  `kernel_context=False`). Suite complète : **400 tests** passés.

#### À discuter / prochaines étapes

- `mlp_dim ≥ M` dans la config si on veut un target d'orthogonalité atteignable (plafond de rang, cf. Q1).
- Variante à noyau explicite + init PCA (§25, reportée) : toujours applicable — avec le fix Q2 elle est
  directement compatible : `init_kernel_from_data` renvoie des colonnes orthonormales (‖K_m‖=1), donc
  φ = K/d = K exactement, sans aucun ajustement d'échelle.
- A/B à lancer : nouveau design (ctx+rope) vs ancien (non-linear, PE additif) sur PDEBench. ⚠️ Mis à jour
  §28 : le mixing point par point a été **supprimé** — `"linear_kernel": false` n'est plus reproductible en
  code ; seule la variante `latent_rope=false` (PE additif latent) reste disponible pour l'A/B.

### 28. ITLNO — simplification : suppression du mixing point par point et de `kernel_norm`, `cond_dim` → concaténation (`pynop/models/LNO.py`, `configs/`, `tests/`)

**Contexte** : suite directe de la revue de design §27, trois demandes utilisateur :
(1) supprimer le branch generator (+ mixing) et le paramètre `linear_kernel` — les bases sont
conditionnées **globalement** (`kernel_context`) ; (2) vérifier si la norme après le mixing
(`kernel_norm`) est encore nécessaire ; (3) faire concaténer le tenseur de conditionnement
(`cond_dim`, défaut None) à l'input au lieu de l'ancienne sémantique embedding+addition.

#### 1. Suppression du mixing point par point (`linear_kernel` / `branch_generator` / `kernel_mixing`)

- Supprimés : le paramètre `linear_kernel`, les modules `branch_generator` et `kernel_mixing`
  (+ leurs initialisations orthogonales) et le bloc forward qui concaténait des features du signal
  point par point au kernel. Le générateur de base n'a plus qu'une seule voie d'entrée : PE + contexte
  global (`kernel_context`, §27).
- Justification (mesures §27) : le mixing rend la transformée quadratique en l'input et dégradait le
  conditionnement de la base à l'init (offdiag/diag KᵀK 0.288 vs 0.149 ; énergie du mode dominant
  44,8 % vs 20,8 %) — le conditionnement global apporte la dépendance à l'input **sans** terme
  quadratique → la voie point par point est strictement dominée : supprimée plutôt que conservée en
  option A/B. ⚠️ Conséquence : les configs legacy `"linear_kernel": false` ne sont plus reproductibles
  (clé inconnue → `TypeError` au build, `build_model` passe les params tels quels).
- Configs nettoyés : `configs/model_ITLNO.json` (clé `"linear_kernel"` retirée) et la cellule ITLNO de
  `notebooks/training_multistep.ipynb` (ligne retirée — notebook legacy, API obsolète sinon).

#### 2. `kernel_norm` supprimé — vérifié non nécessaire

- **Rôle d'origine** (§6/§27) : jauge row-RMS=1 fixant l'échelle absolue du kernel généré pour que
  `it_scale_inverse` ne dégénère pas avec l'échelle du kernel. Depuis §27 les deux transformées
  utilisent φ = K/d → la paire est **exactement invariante à toute mise à l'échelle globale** de K
  (mesuré : max |φ(aK) − φ(K)| ≤ 6e-8 pour a ∈ {0.01, 750}) — le rôle d'origine est obsolète.
- **Poids apprenables morts (preuve + mesure)** : le poids de `kernel_norm` (M paramètres) s'annule
  exactement dans la normalisation par colonne φ = K/d. Mesuré : perturber `kernel_norm.weight` par
  ×[0.3, 2.7] ne change la sortie qu'à ~4e-6 (bruit float32) ; son gradient est ~1e-7 (bruit de
  flottant) contre O(0.1–10) pour les params vivants ; aucun dérive significative sur 50 pas AdamW.
- **Ce qui restait** — la contrainte row-RMS couplant tous les M modes à chaque point spatial
  (énergie de base égale par point) — était un effet de bord non intentionnel, pas un biais
  inductif délibéré : elle combat la localisation spatiale des modes et coûtait O(N·M) + M params morts.
- **Effet mesuré** : l'off-diag de Gram à l'init passe de 0.253 → **0.131** (sampled s=1024, chemin
  driver réel) — la jauge row-RMS gonflait les corrélations inter-modes ; la loss ortho démarre plus
  proche de son target.
- **Recalibration λ_max re-vérifiée** (protocole §26/§27 : données aléatoires, phase fulltraining) :
  base task loss à l'init = 9.4e5, ortho_raw sampled(s=1024) = 0.131 → `ortho_loss_weight = 1e5`
  donne une contribution au poids plein ≈ **1,4 %** — toujours dans la bande 1–3 % → **pas de
  recalibration**, config inchangée.

#### 3. `cond_dim` → concaténation à l'input (remplace embedding+addition)

- Ancienne sémantique : `cond_embedding` (MLPBlock D→hidden) + addition aux features liftées.
  Nouvelle sémantique (cohérente avec FNO / LatentGalerkin) : **concaténation brute** le long de la
  dimension canaux avant le lifting — `lifting = Linear(in_channels + cond_dim, hidden)` ; plus de
  module d'embedding.
- Formes acceptées : `(B, D, H, W)` (champ spatial) ou `(B, D)` (vecteur par échantillon, broadcast en
  champ constant). `ValueError` explicites dans les 3 cas d'erreur : cond manquant alors que
  `cond_dim` est posé / cond fourni sans `cond_dim` / forme incohérente (nb de canaux ou extension
  spatiale).
- Le vecteur contexte (`kernel_context`) inclut automatiquement le cond (pooling après lifting) — la
  base s'adapte aussi au conditionnement. La branche locale (`n_local_conv`) ne voit **pas** le cond
  (détails haute fréquence du champ brut uniquement).
- ⚠️ Compatibilité checkpoints : un modèle entraîné avec `cond_dim` sous l'ancienne sémantique ne se
  charge pas dans la nouvelle architecture (jeu de params différent, largeur du lifting changée).

#### Tests & vérification (env. conda `pytorch`)

- `tests/test_ortho_regularization.py` : tests mode linéaire/non-linéaire supprimés ; ajoutés
  - `test_itlno_basis_reads_only_the_global_summary` — quantitatif : une perturbation point par point
    de moyenne nulle (amplitude 0.1) déplace la base de ~1–2 % en relatif contre 7–30 % pour un shift
    global d'amplitude égale (5 seeds vérifiés). ⚠️ Pas d'invariance exacte : `norm1` rescale chaque
    point par sa propre magnitude **avant** le pooling → fuite O(ε) résiduelle, mesurée et bornée.
  - `test_itlno_basis_per_sample_independent` — la base de l'échantillon i ne dépend que de son propre
    vecteur contexte (pas de fuite inter-échantillons).
  - 3 tests `cond_dim` : concaténation + gradients sur le lifting, équivalence broadcast 2D ↔ champ
    constant explicite, gestion des erreurs.
- `tests/test_attention_ops.py` : la config par défaut d'ITLNO n'a plus **aucun** param mort (exclusions
  `branch_generator`/`cond_embedding` retirées).
- Suite complète : **404 tests passés**.
- Smoke production-scale via le chemin driver réel (`build_model` sur `configs/model_ITLNO.json`,
  grille 128×128, B=4) : forward+backward finis, zéro param mort ; variantes `cond_dim=5` (4D et 2D) OK ;
  chemins d'erreur → `ValueError` clairs. E2E ortho actif mi-warmup : backward → gradients finis sur tous
  les params vivants (`context_mlp` max|grad| ~6e3), `val_ortho_loss` loggé en validation. Combos legacy
  toujours OK : `latent_rope=False`, `kernel_context=False`, `basis_mode="cheb"`,
  `transform_normalization="glob"`, + branche locale.

#### Reliquats de la session tronquée (§27) non documentés jusque-là

- `readme.md` : bannière « Work in progress » retirée + micro-correction de libellé (PNG).
- `configs/model_MSSwinNOv2.json` (non suivi) : nouvelle config variante MSSwinNO (grilles 32/16,
  `enc_num_windows=[8×8, null]`, `model_dim=256³`) — config A/B utilisateur, volatile par convention.

#### Prochaines étapes

- Variante à noyau explicite + init PCA (§25, reportée) : toujours applicable et directement compatible
  avec le design actuel (`init_kernel_from_data` renvoie des colonnes orthonormales → φ = K/d = K).
- A/B PDEBench : nouveau design (ctx+rope, sans mixing ni jauge row-RMS) vs runs existants — comparer aux
  logs Aim/CSV des anciens runs (le code legacy n'est plus reproductible, cf. §1 ci-dessus).

### 29. `SirenBlock` — vérification + modulation FiLM (port CORAL) (`pynop/core/blocks.py`, `tests/test_siren_block.py`)

**Contexte** : préparation d'un autoencodeur INR conditionné pour opérateur neuronal —
encodeur cross-attention vers inducing points → latent z(t) → dynamique latente →
décodeur SIREN modulé évaluant u(x_q, z). Première étape demandée : vérifier le bloc
SIREN existant puis l'étendre à la modulation, en référence au codebase CORAL
(`github.com/LouisSerrano/coral`, `coral/siren.py` — lui-même basé sur
`github.com/EmilienDupont/coin`).

#### Vérification du `SirenBlock` existant (contre vsitzmann/siren officiel + CORAL)

- Structure OK : `num_layers+1` lineaires, pas de sin après la couche finale (= `FCBlock(outermost_linear=True)` officiel).
- Init première couche `U(±1/n_in)` et couches cachées `U(±√(6/n_in)/w0)` : conformes.
- **Bug corrigé — init de la couche finale** : était en `xavier_uniform_` alors que l'officiel
  (et CORAL) appliquent le schéma sine à *tous* les lineaires, y compris le dernier
  (`U(±√(6/n_in)/w0)`). Pour h=64→out=1 : borne 0.30 (Xavier) vs 0.083 (référence) → sorties
  initiales ~4× plus amples. Aligné sur la référence ; test de régression dédié
  (`test_reference_init_bounds` garde `max|w_last| < 0.1`).
- Biases à zéro : conservé (déviation documentée — l'officiel laisse le défaut PyTorch, CORAL
  utilise `U(±w_std)` ; biais nuls = réseau impair en x au départ, choix défendable).
- Note docstring : `num_layers` = nombre d'unités Linear→sin (total lineaires = num_layers+1) —
  même convention que `MLPBlock`, clarifié dans la doc.

#### Modulation FiLM ajoutée (port fidèle de CORAL `ModulatedSiren`)

- Nouvelle classe `LatentToModulation` : un **réseau partagé unique** mappe le latent `(B, d)`
  vers toutes les modulations (`num_layers=1` → simple linéaire = défaut CORAL ; >1 → pile
  Linear+SiLU). ⚠️ Diffère de la description initiale « un MLP distinct par couche » : c'est le
  choix CORAL qui a été porté (moins de params, couplage entre couches) — à réviser si besoin.
- `SirenBlock(..., latent_dim=None)` : optionnel → **state-dict bit-compatible** avec l'ancien bloc
  quand absent (testé : chargement strict d'un checkpoint legacy + forward identique).
- Contrat : `forward(x (B, *, in_ch), latent (B, d))` ; le latent est un **vecteur plat par
  sample** — la réduction des M tokens inducing points se fait en amont (côté encodeur), pas dans
  le bloc. Couches modulées = celles suivies d'un sin (= `num_layers`, la couche finale jamais).
- Paramétrisation CORAL : `h_l = sin(w0·((raw_scale+1) ⊙ (W h + b) + raw_shift))` — scale
  **centré à zéro avec offset +1** (latent nul → modulation ≈ identité), layout du vecteur de
  modulations `[scales toutes couches | shifts toutes couches]`. Flags `modulate_scale` /
  `modulate_shift` (défaut PyNOP : les deux ; configs CORAL typiques : shift seul).
- Init du film net = défaut PyTorch (fidèle CORAL) — alternative non implémentée : zéro-init de la
  tête pour identité *exacte* au départ.
- `latent` passé à un bloc non modulé → `ValueError` explicite (pas de no-op silencieux).

#### Vérifications

- `tests/test_siren_block.py` (9 tests) : structure, bornes d'init + garde anti-Xavier, compat
  state-dict legacy, shapes modulation (B,H,W,C)/(B,N,C), **film zéroé → sortie == SIREN non
  modulé** (invariante clé), gradients film+backbone, variantes scale/shift, erreurs.
- Smoke E2E config CORAL-typique (hidden 256, depth 3, w0=20, latent 256) : 0.53 M params dont
  **75 % dans le film net** (un seul linéaire 256→1536) — si ce ratio gêne : shift-only (÷2),
  `latent_dim` plus petit, ou MLP par couche. Décodage @32 et @64 avec les mêmes poids OK ;
  latent différent → champ différent ; fallback non modulé (`latent=None`) OK.
- Suite complète : **368 tests passés** (dont 21 test_unet qui couvrent `PEBlock(method="siren")`).

#### Prochaines étapes (INR conditionné)

- Encodeur cross-attention → inducing points (M×d), réduction du latent vers le vecteur plat
  attendu par le décodeur (mean-pool ou query unique à arbitrer).
- Dynamique latente z(t)→z(t+dt) (FNO/Swin dans l'espace latent, réutilisable des modèles existants).
- Wrapper Lightning + config pour l'entraînement de l'autoencodeur complet.

### 30. `CoralINR` — port du protocole d'entraînement CORAL : auto-décodage + encodeur explicite + processeur en espace code (`pynop/models/INR.py`, `pynop/training/lightning_model.py`, `pynop/training/train.py`, `pynop/eval/eval.py`, `configs/`, `tests/test_coral_inr.py`)

#### Contexte

Suite directe de §29 (SIREN+FiLM). L'utilisateur a demandé un **wrapper Lightning dédié** car
dans le papier CORAL (Serrano et al., NeurIPS 2023, arXiv:2306.07266 — « Operator Learning with
Neural Fields »), **l'encodeur et le décodeur s'entraînent séparément par une méthode
d'auto-décodage** (§3.4) : ce n'est pas un entraînement end-to-end d'un opérateur feedforward.

Lecture du papier (HTML v2) + de la référence officielle `github.com/LouisSerrano/coral`
(`coral/siren.py`, déjà analysée pour §29). Points clés retenus :

- **Encode (§3.2, Eq. 1)** : pas de réseau encodeur — le code z est obtenu par K pas de GD
  depuis z⁽⁰⁾=0 qui minimisent ℒ = MSE(decode(z), u) sur la grille d'observation. Le même INR
  partagé encode tous les états d'une trajectoire (dynamics modeling, §4.2).
- **Process (§3.2)** : g_ψ mappe z_t → z_{t+dt} ; MLP pour l'IVP, Neural ODE (RK4) pour la
  dynamique. On retient ici un processeur discret par pas (transformer sur M tokens ou MLP plat).
- **Decode (§3.2)** : SIREN modulé (Eq. 3 — **shift-only** dans le papier pour garder un espace de
  modulation petit) ; hypernetwork linéaire z → φ_i.
- **Training (§3.4, Eq. 4–5)** : deux étapes séparées. (1) méta-apprentissage du SIREN+hypernetwork
  par **CAVIA 2ᵉ ordre** (backprop à travers les K pas inner ; Reptile 1ᵉʳ ordre = alternative moins
  chère). (2) processeur entraîné en **espace code** avec INR gelé et codes fixes. « Using 3
  inner-steps for training, or testing, was sufficient » → K=3 par défaut.

#### Arbitrages de design

- **Un seul modèle `CoralINR` + un wrapper `CoralINRModel`**, distincts du feedforward `INR` de la
  session précédente (qui garde son encodeur cross-attention — les deux approches coexistent).
- **La phase est un paramètre du model config** (`"phase": "autoencoder" | "encoder" | "processor"`),
  pas une clé du training config : le gel des params doit exister **avant** `build_optimizer` (qui
  filtre sur `requires_grad`) → trois configs `model_CoralINR_autoenc.json` / `model_CoralINR_encoder.json`
  / `model_CoralINR_proc.json`, identiques sauf `"phase"` (+ `use_explicit_encoder` en phase processeur).
  Le handoff passe par `--init-from` (state-dict strictement identique — même architecture, seul le gel
  diffère ; l'encodeur explicite est donc **construit dans les trois phases** quand défini).
  `--pretrain` sélectionne la section de training.
- **Modulation shift-only par défaut** (`modulate_scale=False`) = fidèle au papier ; scale disponible.
- **Losses** : MSE pur en phase 1 (Eq. 1), MSE espace code en phases 2/3 (encodeur : MSE(enc(u), z*) ;
  processeur : Eq. 5) — les losses du training config ne s'appliquent à aucune des trois ; option
  `field_loss_weight` (défaut 0) = loss de champ auxiliaire via le décodeur gelé, phase processeur
  seulement (permet d'y brancher spectral etc.).
- **RMSE loggé = RMSE champ** (prédictions décodées, no-grad) dans toutes les phases → les checkpoints
  du driver (`monitor="RMSE"`/`"val_RMSE"`) fonctionnent sans modification.
- **Contrat eval conservé** : `CoralINRModel._rollout(inputs, time_idx, cond, training, store_fields,
  on_step)` mime celui de `MultiStepLightningBase` — rollout = code du dernier snapshot de la fenêtre
  initiale (teacher-forcing) puis AR en espace code ; chaque code prédit est décodé et consommé par le
  callback `on_step` (mémoire constante). Seuls les codes nécessaires sont calculés (cache par t) :
  auto-décodage par défaut, passe encodeur explicite si `use_explicit_encoder=True`.
- **Encodeur explicite** (`encoder_mode`, défaut None = protocole 2 phases d'origine) : réutilisation de
  l'`INREncoder` cross-attention du feedforward `INR` (invariance de résolution, PE adaptatif), sortie
  aplatie en code plat (B, M·d). Choix : **construit dans toutes les phases** quand défini → state-dict
  identique pour les handoffs stricts ; gelé hors de sa propre phase. `use_explicit_encoder=True`
  (config processeur) → `_rollout`/`forward` n'ont plus à payer les K pas GD en inférence.
- **Prior gaussien sur les codes** (`latent_penalty`, défaut 0 = désactivé) : pénalité L2 λ‖z‖² ajoutée à
  l'objectif inner — DeepSDF (Park et al., 2019), la référence de la littérature pour stabiliser l'espace
  latent d'un autodécodeur et faciliter un entraînement ultérieur d'un encodeur explicite. Forme brute par
  échantillon `λ·mean_B(‖z_i‖²)` : le ressort GD est `2λz` par composante, indépendant de la dimension du
  code (fidèle DeepSDF). Appliquée dans les trois phases → **même valeur requise dans les trois configs JSON**
  (cohérence des codes) ; contribution loggée `latent_penalty` en phase 1. ⚠️ Recommandé > 0 pour la phase
  encodeur : le prior compacte les cibles z* près de l'origine et rend la régression plus facile (sans prior,
  GD depuis 0 reste déterministe donc la cible est définie, mais moins stable).

#### Implémentation

- `CoralINR.encode(target, coords, second_order=None)` : la boucle inner. z feuille `(B, M*d)` init 0 ;
  à chaque pas `gz = autograd.grad(mse(decode(z), u), z)`. Objectif inner = MSE + `lambda*||z||^2`
  si `latent_penalty>0` (prior gaussien DeepSDF).
  - **2ᵉ ordre** : `create_graph=True`, `retain_graph=False` (unrolling MAML canonique — le graphe du
    gradient porte la chaîne). La loss outer est évaluée au **code final z^K** (après la boucle ;
    décode supplémentaire, aucun surcoût mémoire pic) — correction d'un décalage z^(K−1)→z^K.
  - **1ᵉʳ ordre** : `retain_graph=True` **obligatoire** sur chaque pas (la somme des K losses est
    backpropagée une seule fois à la fin — bug classique sinon : « graph freed »), z détaché +
    `requires_grad_(True)` entre les pas (losses aux codes pré-mise-à-jour).
  - Le tout sous `torch.enable_grad()` : indispensable car l'eval et la validation Lightning tournent
    sous `no_grad` mais ∂loss/∂z exige un graphe (sinon « does not require grad »).
- Phase 2 (encodeur) : `_encoder_step` — cibles z* = codes auto-décodés **détachés** de l'INR gelé
  (`_code_of` par snapshot, même profil de coût que la phase processeur), prédiction `encode_explicit(u)`
  (un seul passe `INREncoder`, graphe uniquement via les params encodeur) ; loss = MSE espace code sur
  tous les B×T snapshots du batch. RMSE loggé = RMSE champ de decode(enc(u)) (no-grad). Gel : phase
  "encoder" → tout est gelé sauf `encoder.*` ; phase "autoencoder" avec encodeur construit → l'encodeur
  est gelé (ses cibles bougent pendant la méta-apprentissage) ; phase "processor" → INR + encodeur gelés.
- Phase 3 (processeur) : `_codes_for` auto-décode les T snapshots du batch (INR gelé → graphe uniquement
  via z, libéré à chaque pas) ; rollout code-space avec curriculum AR + pondération temporelle + BPTT
  identiques à la base. Coût inhérent CORAL : T×K décodes SIREN par step d'entraînement (pas de cache
  des codes entre steps — les fenêtres stride se chevauchent, optimisation possible plus tard).
- `use_explicit_encoder` : `_rollout.get_code(t)` et `CoralINR.forward` passent par l'encodeur explicite
  au lieu du auto-décodage (inférence bon marché après la phase 2) ; l'**entraînement** de la phase 3
  reste sur codes auto-décodés (fidèle CORAL — les codes y sont fixes).
- Dispatch : `_is_coral_inr(model)` = `hasattr(model, "inr") and hasattr(model, "process")` (même style
  que `_is_deeponet`) ; câblé dans `train.py` (avant le fallback MultiStepNOModel) et `eval.py`.

#### Vérifications

- `tests/test_coral_inr.py` (**35 tests**) : construction/gel par phase (3 phases)/compat state-dict
  (2 et 3 phases), encode sous no_grad, **convergence méta-apprentissage** (MSE recon 0.46 → ~0.002 en
  15 pas outer, les deux ordres), **formule exacte de l'objectif inner avec/sans prior** (second ordre :
  `MSE(z^K) + lambda*mean(||z||^2)` vérifié par recomputation au code final ; premier ordre K=1 exact),
  trajectoire GD modifiée par le prior, logging `latent_penalty` quand activé, **phase encodeur** :
  gradients encodeur sans toucher l'INR/processeur gelés, dispatch `forward` sur `use_explicit_encoder`
  (perturbation de l'encodeur change la sortie si et seulement si le flag est actif), **convergence de
  l'encodeur vers les codes auto-décodés** (MSE code ×0.5 en 200 pas après handoff strict), rollout avec
  encodeur explicite, apprenabilité du processeur en espace code (MSE 0.006 → ~0), gradients processeur
  sans toucher l'INR gelé (même à travers la loss de champ auxiliaire), runs Trainer complets des trois
  phases avec métriques `RMSE`/`val_RMSE`/`AR_steps`/`latent_penalty`, contrat `_rollout`
  (`num_predictions = T − n_slices`, callback, store_fields), invariance de résolution (16² / 32² / 48×32).
- Chemin driver réel : `build_model` sur les trois configs JSON → dispatch correct ; phase autoencoder =
  5.19 M params trainables, phase encodeur = 0.10 M seulement (encodeur seul), phase processor = 0.79 M
  (INR + encodeur gelés) — confirmé par la table de params Lightning ; **handoffs stricts** autoenc →
  encoder → proc vérifiés (`load_state_dict(strict=True)`).
- **Suite complète non régressée** : **403 tests** passés.

#### Prochaines étapes

- Entraînement réel PDEBench (3 phases) : phase 1 autoencoder (`--pretrain`) → phase 2 encodeur
  (`--init-from` ckpt ph1, `latent_penalty > 0` recommandé pour des cibles z* compactes/stables) →
  phase 3 processeur (`--init-from` ckpt ph2) ; valider la convergence de l'auto-décodage sur données
  réelles et que l'encodeur explicite reproduit les codes (RMSE champ ≈ auto-décodage en eval) ; leviers
  si mémoire/coût trop élevés : `meta_order="first"`, `n_decode_samples` ↓, K ↓, cache des codes.

### 31. `INR` feedforward — entraînement multi-phase flexible + revert CoralINR à 2 phases (`pynop/models/INR.py`, `pynop/training/lightning_model.py`, `pynop/training/train.py`, `configs/`, `tests/test_inr_model.py`)

#### Contexte

L'utilisateur a clarifié que le modèle **CoralINR était finalisé** (protocole CORAL 2 phases :
autoencoder → processeur) et que l'entraînement multi-phase demandé concernait le modèle **`INR`**
feedforward (encodeur cross-attention + dynamique transformer + décodeur SIREN+FiLM), pas CoralINR.
La session précédente avait à tort ajouté un encodeur explicite + phase "encoder" à CoralINR.

#### Revert CoralINR

- Supprimé de `CoralINR` : params `encoder_mode`, `use_explicit_encoder`, construction de l'encodeur,
  méthode `encode_explicit()`, phase `"encoder"` (validation + gel), dispatch dans `forward()`.
- Supprimé de `CoralINRModel` : `_encoder_step()`, dispatch "encoder" dans training/validation steps,
  chemin encodeur explicite dans `_rollout.get_code`, print encoder.
- Configs : supprimé `model_CoralINR_encoder.json` ; retiré `encoder_mode`/`use_explicit_encoder` des
  deux configs restantes (autoenc + proc).
- Tests : retirés les 10 tests encodeur de `test_coral_inr.py` (classe `TestEncoderPhase`, assertions
  encoder dans construction/validation, parametrize "encoder" du trainer run) → 25 tests restants.
- Gel CoralINR restauré : "autoencoder" = INR seul trainable (processor gelé), "processor" = processor
  seul (INR gelé).

#### Modifications de la classe `INR`

- **Nouveaux params constructeur** (sans poids, n'affectent pas le state dict) :
  - `n_inner_steps` (K=3), `inner_lr` (α=1e-2), `latent_penalty` (λ=0), `meta_order` ("second") —
    hyperparams de l'auto-décodage, doivent être identiques dans tous les configs d'un protocole.
  - `phase` : "autoencoder" | "encoder" | "processor" — contrôle le gel à la construction.
  - `freeze_enc_dec_in_proc` (True) : en phase processor, geler enc+dec (True) ou fine-tuning joint (False).
  - `ae_mode` : "meta" (CORAL-style, 3 phases) | "direct" (classique, 2 phases). Validation :
    `phase="encoder"` exige `ae_mode="meta"`.
- **Gel par phase** :
  - "autoencoder" : dynamique gelée ; enc+dec trainables. Le wrapper gèle en plus l'encodeur si meta.
  - "encoder" : dec+dynamique gelés ; encodeur seul.
  - "processor" : enc+dec gelés par défaut ; dynamique seule (ou tout si `freeze_enc_dec_in_proc=False`).
- **Méthodes composants** exposées pour l'entraînement par phases :
  - `encode_only(x, cond)` → (B, M, d) tokens.
  - `decode_only(z_flat, coords)` → (B, H*W, C_out).
  - `apply_dynamics(tokens)` → (B, M, d) (stack TransformerBlock + norm).
  - `autodecode(target, coords, second_order=None)` → (z detached, loss) — K pas GD sur code plat
    depuis 0, même implémentation que `CoralINR.encode` (CAVIA/Reptile, prior L2 optionnel,
    `torch.enable_grad()` pour les contextes no_grad).
- `forward()` refactorisé pour utiliser ces méthodes (comportement identique vérifié par test).

#### Wrapper Lightning `INRModel` (nouveau)

- Dispatch auto dans train.py via `_is_inr(model)` (heuristic : `encoder` + `dynamics_blocks` +
  `decoder`) — placé après `_is_coral_inr`, pas de conflit.
- **Phase "autoencoder"** :
  - `ae_mode="meta"` : méta-apprentissage du décodeur via auto-décodage (identique à CoralINRModel) ;
    encodeur gelé par le wrapper (pas dans le graphe).
  - `ae_mode="direct"` : reconstruction directe MSE(decode(encode(u)), u) sur tous les B×T snapshots ;
    enc+dec reçoivent des gradients, dynamique hors graphe.
- **Phase "encoder"** (meta seulement) : cibles = codes auto-décodés gelés (tous B×T snapshots),
  loss MSE(encode(u).flatten(), z*) en espace code ; RMSE loggé = RMSE champ de decode(enc(u)).
- **Phase "processor"** : dynamique en **espace token** (B, M, d) — pas de code plat comme CoralINR.
  Loss MSE(apply_dynamics(z_t), z*_{t+1}) avec curriculum AR + pondération temporelle + BPTT identiques
  à `MultiStepLightningBase`. Codes teacher-forcing via l'encodeur explicite (un seul passe forward).
  Optionnelle loss de champ auxiliaire si des losses sont configurées.
- **Eval** : `_rollout` respecte le contrat `MultiStepNOModel._rollout` — codes par encodeur (pas de
  boucle GD), dynamique AR, décode par pas, callback `on_step`.
- `RMSE`/`val_RMSE` = RMSE champ dans toutes les phases → monitoring checkpoints du driver inchangé.

#### Configs (5 fichiers)

- Protocole A : `model_INR_coral_{autoenc,encoder,proc}.json` — mêmes params d'architecture, seuls
  `"phase"` et `"freeze_enc_dec_in_proc"` varient.
- Protocole B : `model_INR_classical_{ae,proc}.json` — idem avec `ae_mode="direct"`.
- Tous partagent la même architecture (9.48 M params) → state-dict compatible entre protocoles et
  phases (handoffs `--init-from` stricts vérifiés).

#### Tests (`tests/test_inr_model.py`, 38 tests)

- Construction/gel : toutes les combos phase×ae_mode, joint fine-tune, validation des erreurs.
- Composants : shapes encode_only/decode_only/apply_dynamics, forward == composition des composants.
- Auto-décodage : shapes/detach, no_grad, convergence méta (2 ordres), gradients isolés au décodeur.
- AE directe : convergence reconstruction, gradients enc+dec.
- Phase encodeur : gradients isolés à l'encodeur, **convergence vers les codes auto-décodés** après
  handoff strict du décodeur méta-apprenti.
- Phase processeur : gradients dynamiques sans toucher enc/dec gelés, apprenabilité du mapping token.
- Wrapper INRModel : rejet non-INR, gel encodeur en meta (pas en direct), runs Trainer complets des 5
  combos phase/mode avec `RMSE`/`val_RMSE`, `latent_penalty`, `AR_steps`, contrat `_rollout`,
  invariance de résolution.

#### Vérifications

- **Suite complète non régressée** : **431 tests** passés (25 CoralINR + 38 INR + 368 autres).
- Build des 5 configs via `build_model` → dispatch correct, params trainables cohérents avec le gel.

#### Prochaines étapes

- Entraînement réel PDEBench : comparer protocole A (3 phases) vs B (2 phases) sur le même dataset ;
  tester `freeze_enc_dec_in_proc=True/False` en phase processeur ; `latent_penalty > 0` recommandé
  pour la phase encodeur du protocole A.

### 32. Orchestrateur multi-phasé INR + pertes de l'AE classique (`pynop/training/train.py`, `pynop/training/lightning_model.py`, `configs/`, `tests/test_inr_model.py`)

#### Contexte / demande

Lancer **en une commande** les 3 phases du protocole CORAL-style (ou les 2 phases du protocole
classique) au lieu de chaîner manuellement trois/lancements avec `--init-from`. Et, pour l'AE
**classique** (`ae_mode="direct"`), utiliser par défaut une perte **MSE + Spectral + Sobolev**
au lieu d'un simple MSE.

#### Décision — fonction dans `train.py` (pas un script séparé)

- `run_training()` est déjà réutilisable : il charge configs/modèle/dataloaders/checkpoints/logs/Aim
  et **retourne le logdir** ; les checkpoints partent dans `<logdir>/last.ckpt`. Chaîner = appeler
  `run_training()` en boucle avec `init_from=<logdir précédent>/last.ckpt`. Un script séparé aurait
  dupliqué tout ce câblage ou importé de train.py de toute façon, et créé un 2ᵉ entry point divergent
  de la convention « un seul driver config-driven ». Le chaînage par retour de logdir évite aussi le
  parsing fragile de stdout d'un shell script. (`run_all.sh` orchestre *plusieurs modèles × 1 phase* ;
  le cas INR est *1 modèle × phases séquentielles dépendantes*, d'où l'orchestrateur Python.)

#### Implémentation

- **`run_inr_phases(model_config_paths, training_config_path, device, output_root, pretrain_indices)`**
  dans `train.py` : parcourt les ModelConfigs en ordre, chaque phase (sauf la 1ʳᵉ) warm-start via
  `init_from = logdirs[i-1]/"last.ckpt"` ; règle pretrain par défaut `{0}` (1ʳᵉ phase sur `"pretraining"`,
  le reste sur `"fulltraining"`), surridable via `pretrain_indices` (`[]` = tout fulltraining). En cas
  d'échec d'une phase : les checkpoints précédents restent sur disque, l'erreur est enveloppée dans un
  `RuntimeError` nommant la phase (re-levée → exit non nul) ; reprise manuelle via `--init-from`.
- **CLI** (`parse_args`/`main`) : deux modes mutuellement exclusifs. Simple (inchangé) :
  `MODEL.json TRAINING.json [--pretrain]`. Multi : `--phases M1 [M2 ...] --training-config T.json
  [--pretrain-phases IDX,...]`. Les positionnels deviennent optionnels (`nargs='?'`) ; validation croisée
  dans `main` (SystemExit sur combo ambiguë). Mode simple intact → `run_all.sh` et commandes existantes OK.
- **Pertes AE classique** : `_autoencoder_step_direct` consomme désormais la liste `self.loss_fn`
  (config `losses:`) en **channels-first** `(B,C,H,W)` — conversion indispensable car `SpectralLoss`/
  `SobolevLoss` exigent ce layout (l'ancien code passait channels-last). Repli sur MSE simple si aucune
  loss configurée. Le chemin méta (CORAL, Eq. 1 = MSE pur) est inchangé.
- **Pondération** : nouvelle clé `shared_params.ae_loss_weights` (scalaire ou liste ; absent → poids
  unitaires égaux), lue uniquement par le wrapper INR (`ae_loss_weights` de `INRModel.__init__`, normalisée
  comme `loss_weights`). Choix utilisateur : **clé dédiée** plutôt que réutiliser `loss_weights=[1e4,...]`
  (calibrée pour l'auxiliaire du processeur — la réutiliser ici équivaut à une LR effective ×1e4 → divergence).
  `_weighted_losses` gagne un paramètre optionnel `per_loss_weights` (backward-compatible) ; ajouté à
  `training_PDEBench.json` (`[1.0,1.0,1.0]`, ignoré par les autres modèles).

#### Tests (`tests/test_inr_model.py`, +12 tests → 50 dans le fichier)

- **Pertes AE** : poids unitaires par défaut ; normalisation scalaire/liste/mismatch ; **chaque perte
  câblée en channels-first** (bascule d'un poids unique reproduit exactement cette perte seule — prouve le
  layout) ; `ae_loss_weights` ignore bien les `loss_weights=[1e4]` du processeur ; gradients enc+dec à
  travers l'objectif multi-pertes ; run Trainer complet avec les 3 losses (`loss`/`val_RMSE`).
- **Orchestration** (mock de `run_training`) : chaînage `init_from` + règle pretrain par défaut ; override
  `pretrain_indices=[]` / `[0,1]` ; propagation d'erreur (RuntimeError nomme la phase, checkpoints préservés) ;
  entrées invalides (`ValueError`). Parser `--pretrain-phases` (absent/vide/liste/invalides).

#### Vérifications

- **Suite complète non régressée** : **443 tests** passés (50 INR + 25 CoralINR + 368 autres), ~22 s.
- Parsing CLI validé sur les deux modes + tous les cas ambigus ; `--help` propre.

#### Prochaines étapes

- Entraînement réel PDEBench via `--phases` (les deux protocoles) — voir §31 pour les configs et le
  choix des hyperparams (`latent_penalty`, `meta_order`).

### 33. Notebook interactif d'entraînement INR CORAL-style + visualisation (`notebooks/training_INR_coral_PDEBench.ipynb`)

#### Demande

Un notebook (dans `notebooks/` du codebase, inspiré des notebooks de `/run/media/jlux/SSD2/pyNOP`) pour
réaliser l'entraînement **3 phases** CORAL-style de l'INR, avec visualisation du modèle (**torch summary**)
et, après entraînement, des reconstructions en **AE pur** et en **rollout prédictif autorégressif**.

#### Structure (26 cellules : 12 code / 14 markdown)

- Config avec toggle `QUICK` (`True` = smoke test rapide : 3 époques/phase, peu d'échantillons ;
  `False` = protocole complet fidèle à `training_PDEBench.json`). Architecture INR partagée par les 3
  phases (seule la clé `phase` change) ; hyperparams d'auto-décodage sans poids.
- **Torch summary** : `torchinfo.summary(model, input_data=...)` trace encodeur → dynamique → décodeur
  SIREN+FiLM + répartition des paramètres par composant (encoder/dynamics/decoder).
- **Entraînement en-process** : helper `train_phase(phase, section, init_state)` construit le modèle pour la
  phase (gel correct), warm-start strict depuis l'état précédent, optimiseur sur les params trainables,
  wrapper `INRModel` + `pl.Trainer.fit`. Les 3 phases s'enchaînent en transmettant le state dict.
- **Visualisation** : `ae_reconstruct` (encode→decode par snapshot) et `predictive_rollout` (seed sur un code
  GT puis `apply_dynamics`+`decode` en AR pur — miroite `INRModel._rollout` inférence), affichés via
  `plot_interactive` (`notebooks/utils.py`) + courbe d'erreur du rollout.

#### Bug détecté à la validation (corrigé)

- **Mismatch de device dans torchinfo** : le modèle est sur CUDA (`.to(device)`) mais
  `input_data=torch.randn(...)` était créé sur CPU → `RuntimeError: Expected all tensors to be on the same
  device`. Corrigé en passant `device=device` à `torch.randn` (les notebooks de référence font bien `.to("cuda")`
  sur les données d'entrée).

#### Validation

- **Exécution end-to-end GPU** (`nbconvert --execute`, variante aggressive-quick : 1 époque/phase, méta 1ᵉʳ
  ordre, très peu d'échantillons) : **12/12 cellules exécutées, 0 erreur**, sur données PDEBench réelles —
  summary OK, 3 phases chaînées OK, reconstructions AE + rollout AR + courbe d'erreur générés (figures plotly).
- Notebook livrable strictement valide (`nbformat.validate`), sans outputs résiduels.

#### Prochaines étapes

- Entraînement complet : `QUICK = False`, relancer toutes les cellules ; checkpoints dans
  `runs/INR_coral_<timestamp>/<phase>/last.ckpt`. Évaluation complète via `pynop.eval.eval`.

### 34. INR phase 1 (autoencoder méta) — stagnation totale : diagnostic + fix de la convention inner-loss (`pynop/models/INR.py`, `tests/test_coral_inr.py`)

#### Demande

La phase 1 du run PDEBench réel ne s'entraîne pas : loss plate sur tout le run (300 époques,
5099 steps). Vérifier les logs (`notebooks/runs/INR_coral_20261104-143235/autoencoder`) et les
hyperparamètres du papier CORAL (arXiv:2306.07266, annexe B — p. 20+).

#### Diagnostic (preuves)

- **Logs** : `loss_step` ≈ 0.0018–0.0027 dès le step 19, aucune tendance sur 5099 steps ;
  `RMSE_step` ≈ 0.043–0.052 plat. Un seul pic (step 3759 : loss=0.128).
- **Profil d'amplitude du dataset** : E[u²(t=0)] = **1.01** (blob gaussien initial), t≥2 →
  ≈ 0.002–0.005 (décroissance quasi instantanée, remontée lente jusqu'à 0.0055 à t=50).
- **Interprétation exacte** : `loss = E[u²](meta-batch)` — le décodeur est non corrélé avec u et
  l'auto-décodage ne fit rien. Le pic step 3759 = un meta-batch contenant le snapshot t=0 :
  (1/8)·1.0 + (7/8)·0.002 ≈ **0.13** ✓. Donc « stagnation » = zéro apprentissage, pas de plateau
  d'optimisation.
- **Boucle inner morte à l'init** : ‖∇_z L‖ ≈ 2e-3 (données brutes) / ~1e-2 (variance unitaire),
  max|gz| ≈ 6.5e-5 sur 8192 composantes ; finite-diff : une perturbation ‖dz‖≈26 ne change la sortie
  que de ≤0.17. Même avec le film net ×30, K=3 pas ne réduisent le MSE que de 0.2 %. **C'est normal** —
  la boucle inner est faible à l'init chez CORAL aussi ; c'est le méta-apprentissage outer qui la
  construit sur des milliers d'époques (papier Fig. 8 / C.7 : réduction ×10 du MSE de reconstruction
  en 2ᵉ ordre, instable en 1ᵉʳ).
- **Graphe CAVIA correct** : les gradients outer atteignent tous les params du décodeur (vérifié) —
  pas de bug de graphe. Le gradient outer sur le film net est ~1e-9 (∂decode/∂z ≈ 0), celui sur la base
  SIREN = gradient de reconstruction classique (~1e-4..1e-2).
- **Cause racine = bug de port** : `autodecode`/`encode` utilisaient `F.mse_loss(pred, t_flat)` qui
  **moyenne sur le meta-batch B** → chaque code reçoit un gradient divisé par B. CORAL multiplie la MSE
  per-element par `batch_size` (`coral/metalearning.py`, commentaire : « each set of modulations is fit
  independently and the size of the gradient should not depend on how many elements are in the batch »).
  Avec `n_decode_samples=8`, le α effectif était 0.01/8 et le signal outer CAVIA cassé.

#### A/B test décisif (CPU, grille 64×64, B=8, K=3, 150 steps outer, probe auto-decode MSE)

| Configuration | Trajectoire probe MSE |
|---|---|
| (a) actuel : `F.mse_loss` inner + AdamW(2e-4, wd=5e-4) | 0.132 → **plat** → 0.143 (aucun apprentissage) |
| (b) convention CORAL (×B) + Adam(2e-4) | 0.132 → **0.123** (descente nette, −7 % en 150 steps) |
| (c) convention CORAL + AdamW(2e-4, wd=5e-4) | **identique à (b)** au step près |

→ La normalisation inner-loss est le facteur unique ; l'optimiseur (Adam vs AdamW+wd) n'a pas d'effet.
Après fix, `autodecode` reproduit exactement la trajectoire de (b)/(c).

#### Fix appliqué

- `INR.autodecode` **et** `CoralINR.encode` : inner loss = MSE par échantillon **sommé sur le meta-batch**
  `((pred - t_flat)²).reshape(B, -1).mean(dim=1).sum()` ; `latent_penalty` passé de `.mean()` à `.sum()`
  (même convention — le ressort GD reste `2λz_i` par échantillon). Docstrings mis à jour.
- ⚠️ **Échelle de la loss loggée** : `loss` vaut désormais B× le MSE moyen (B = `n_decode_samples`) →
  comparer les ordres de grandeur via le RMSE, pas la loss brute.
- Tests : `tests/test_coral_inr.py` — helper `_recon_mse` + 2 assertions alignés sur la convention ;
  import `F` inutilisé retiré. **Suite complète : 443 passés.**

#### Hyperparamètres CORAL (annexe B, p. 20+ — dynamics modeling / Navier-Stokes)

- INR : d_z=128, depth 4, width 128, **ω₀=10** ; init SIREN = Sitzmann (identique à la nôtre),
  hypernetwork = init PyTorch par défaut.
- Phase INR (méta) : batch **64 fonctions**, **10 000 époques**, λ_outer = **5e-6** (Adam, pas de wd),
  α_inner = 1e-2, K = 3 ; scheduler ReduceLROnPlateau (patience 250, min 1e-5).
- Codes : z-score normalisation avant le processeur (B.1.2) — std des codes « raw » dans [1e-3, 5e-2].
- C.8 : w₀=30 améliore légèrement la reconstruction NS (donc w₀=30 défendable, dépend du dataset).

#### Pistes secondaires (non appliquées — choix utilisateur)

Notre run s'écartait aussi de CORAL sur le budget et l'échelle :
1. **Budget outer** : ~5 000 updates vs ~310 000 chez CORAL (~60×). Augmenter époques pretraining
   (300 → 1000+) et/ou `n_samples` (40 → 400) pour laisser le méta-apprentissage converger.
2. **Meta-batch** : `n_decode_samples` 8 → 32–64 (gradient outer moins bruité, taille batch CORAL).
3. **Normalisation des données** : std du champ ≈ 0.13 non normalisé (CORAL travaille sur données
   normalisées) ; `scale=1/std` dans le dataloader rendrait les gradients O(1) (‖gz‖ mesuré ×6 en
   variance unitaire).
4. **Dimension de code** : M·d = 8192 vs d_z = 128 — GD à K pas depuis 0 bien plus difficile, et l'init
   du film net rétrécit comme √(1/d_z). Options : réduire `num_latent`×`latent_dim`, ou scaler l'init du
   film net par ~√(8192/128) ≈ 8.
5. **w₀** : essayer 10 (défaut CORAL) — secondaire (C.8).

 ### 35. INR : dataloader classique pour les phases décodeur/encodeur + séparation du driver INR + visualisation par phase dans le notebook (`pynop/dataloader`, `pynop/training`, `notebooks`)

 #### Demande

1. L'entraînement des **décodeurs et encodeurs** (phases autoencoder/encoder) n'a pas besoin d'un
   dataloader qui génère des séries temporelles — un dataloader classique suffit. Intégrer ça dans
   les scripts d'entraînement INR.
2. Séparer les routines d'entraînement des modèles INR des autres modèles de neural operators
   (lisibilité).
3. Mettre à jour le notebook `training_INR_coral_PDEBench.ipynb` : une cellule de visualisation
   **après chaque phase** — qualité de l'autodecodeur, de l'autoencodeur, et du modèle complet avec
   prédiction de trajectoire.

 #### Changements

 1. **`SnapshotDataset`** (`pynop/dataloader/dataloader.py`) : vue « classique » d'un
    `TemporalWindowDataset` construit en `T_unroll=1` — chaque item est une frame unique
    `(field [C,H,W], t0[, cond])`. Implémentée par **composition** (pas de sous-classe par format) :
    elle réutilise tous les hooks format (lecture HDF5, concat porosity, coefficients ayz2 → `cond`,
    normalisation, modes RAM/disk) et délègue les attributs (`sample_ids`, `load_trajectory`, ...) via
    `__getattr__`. `build_dataloaders(..., snapshot_mode=True)` : `T_unroll=1, step=1` (le `delta_ts`
    est ignoré — toutes les frames de `[min_id, max_id]` sont des échantillons), retourne
    `window_size=1`, message « SNAPSHOT mode ».
 2. **Wrappers Lightning** (`pynop/training/lightning_model.py`) : `_unpack_batch` de `INRModel` et
    `CoralINRModel` accepte les batches snapshots (fields 4-D `[B,C,H,W]`) en les promouvant à une
    fenêtre d'une frame — tous les steps de phase voient le même contrat `(B,T,C,H,W)`. Garde-fou
    `_check_windowed` dans la phase **processor** (train + val, les deux wrappers) : `T <= n_slices`
    → `ValueError` explicite au lieu d'un rollout vide silencieux.
 3. **Driver** (`pynop/training/train.py`) : `run_training` sélectionne automatiquement le mode
    snapshot — INR phases `"autoencoder"`/`"encoder"`, CoralINR phase `"autoencoder"` (le processeur
    reste fenêtré, rollouts AR). **Séparation** : `run_inr_phases` + parser `--pretrain-phases`
    déplacés dans le module dédié **`pynop/training/train_inr.py`** (driver INR complet, entry point
    `pynop-train-inr`, usage `python -m pynop.training.train_inr --phases M1.json ... --training-config T.json`).
    Backward-compat : re-export paresseux PEP 562 dans `train.py` (`from pynop.training.train import
    run_inr_phases` et `_parse_pretrain_phases` continuent de fonctionner) ; le flag `--phases` de
    `pynop.training.train` est conservé et délègue au driver dédié.
 4. **Notebook** (`notebooks/training_INR_coral_PDEBench.ipynb`, 26 cellules) :
    - `make_dataloaders(phase_name, section)` — mode snapshot pour autoencoder/encodeur, fenêtré pour
      le processeur ; `train_phase` construit les loaders par phase.
    - Helper `load_inference_model(state)` (architecture complète sans gel + chargement strict).
    - **Cellules de visualisation après chaque phase** : (1) qualité de l'**auto-décodeur** — K pas de
      GD depuis z=0 puis `decode(z*)` sur des snapshots de validation (`autodecode_reconstruct`) ;
      (2) reconstruction **AE pur** — `encode(u) → decode(encode(u))` sur les mêmes snapshots
      (`ae_reconstruct`) ; (3) **prédiction de trajectoire complète** — rollout AR depuis un seed
      (`predictive_rollout`) + courbe d'erreur par pas. Les anciennes cellules de visualisation en fin
      de notebook sont remplacées par celles-ci.
    - Phase 2 : warm-start par défaut = chaînage depuis `state` (l'option checkpoint disque reste en
      commentaire).

 #### Décisions & gotchas

 - **Composition plutôt que sous-classement** : un `SnapshotDataset` par format aurait dupliqué la
   lecture HDF5/normalisation ; la vue par composition fonctionne pour les 5 formats sans code
   supplémentaire. Le contrat batch snapshot est 4-D (le tenseur par échantillon du dataset de base
   est `(T_unroll=1, C, H, W)` — **4-D**, le 5-D n'apparaît qu'après collation du DataLoader).
 - **Pickle** : pendant l'unpickling (workers du DataLoader), pickle probe `hasattr(inst, "__setstate__")`
   **avant** la restauration de l'état → `__getattr__` doit lever `AttributeError` (pas `KeyError`)
   quand `base` n'est pas encore dans `__dict__`, sinon le round-trip échoue. Testé sur tous les
   protocoles pickle + `num_workers=2`.
 - **Garde-fou processor** : sans lui, un batch snapshot en phase dynamique donne `total_steps = T-n < 0`
   → boucle vide → loss 0 silencieuse. Le `ValueError` pointe vers le bon type de dataloader.

 #### Validation

 - 16 tests ajoutés (7 `test_dataloader.py` : contrat item, range temporelle, délégation, guards,
   pickle, snapshot_mode pdebench + ayz2/cond ; 7 `test_inr_model.py` : promotion 4-D→5-D, Trainer runs
   snapshots meta/direct/encoder, rejet processor ; 2 `test_coral_inr.py`) — **suite complète : 459 passés**.
 - Smoke test end-to-end `run_training` sur données PDEBench réelles (INR autoenc → « SNAPSHOT mode »,
   INR processor → fenêtré, 1 époque CPU chacun).
 - Dry-run du notebook sur données réelles : loaders par phase + les 3 helpers d'inférence + round-trip
   strict de `load_inference_model` — OK.

  ### 36. INR phase 1 (autoencoder méta) — stagnation persistante après le fix §34 : diagnostic de l'écart d'amplitude + normalisation des cibles (`notebooks/training_INR_coral_PDEBench.ipynb`)

  #### Demande

  Le run PDEBench réel relancé dans le notebook (post-fix §34, snapshot mode §35) montre la même
  stagnation que précédemment. Vérifier les paramètres d'entraînement et proposer une solution.

  #### Diagnostic (preuves)

  - **Run analysé** : `INR_coral_20261104-175145/autoencoder` (~epoch 97/300, step ~5600).
    `val_RMSE_epoch` parfaitement plat à ~0.104 (quintiles 0.1037 | 0.1049 | 0.1037 | 0.0967 | 0.1057) ;
    `loss_step` médiane 0.017, 16 % des steps > 0.5 (spikes = meta-batch contenant un frame t=0).
  - **Le fix §34 est bien actif** : pynop est installé en *editable* vers ce repo ; `INR.autodecode`
    contient la convention sommée ; le LR OneCycleLR monte bien à 2e-4 (vérifié dans le CSV).
  - **Probe directe du checkpoint** (auto-décodage K=3 depuis z=0, frames de validation) :
    RMSE = std **sur tous les frames** — t=0 : 1.0029 vs std 1.0025 ; t≥4 : ratio RMSE/std ∈ [1.03, 1.29].
    Le décodeur prédit zéro partout → stagnation totale, signature identique à l'avant-fix §34.
  - **Cause racine = écart d'amplitude des cibles** (profil du dataset, 60 sims) :
    std(t=0) ≈ 1.0 pour **toutes** les simulations (min 0.99 / max 1.01), std(t≥2) ≈ 0.04–0.07 →
    écart d'énergie ~400× entre le frame initial et tous les autres. En snapshot mode (`step=1`,
    `min_id=0`), chaque pool contient ces frames t=0 : (a) la boucle inner GD depuis z=0 a des
    gradients minuscules sur les frames bas-amplitude → leurs codes restent ≈ 0 ; (b) le signal outer
    CAVIA est dominé par l'énergie des frames t=0 ; (c) `val_RMSE` est lui-même dominé par t=0
    (1 frame sur 51 porte ~97 % de l'énergie totale).
  - **A/B test décisif** (CPU, 64×64, S=8, K=3, Adam(2e-4), 150 steps outer — même setup que §34) :

    | Setup | loss (step 0 → 149) | probe t=0 RMSE | probe late RMSE |
    |---|---|---|---|
    | A : données brutes incl. t=0 (config notebook) | 0.041 → 0.020 (plat à E[u²]) | 1.0042 → **1.0041** (zéro apprentissage) | 0.0605 → 0.0527 (−13 %, ≈ prédicteur nul) |
    | B : frames t≥4 × 20 (cibles O(1)), init fraîche | 9.07 → **0.67** (−93 %) | — (hors distribution) | 1.52 → **1.14** (−25 %, toujours en descente) |

    → L'écart d'amplitude tue le méta-apprentissage ; des cibles O(1) relancent la descente
    immédiatement. Le fix §34 (convention inner-loss) restait nécessaire mais insuffisant.
  - **Validation à l'échelle complète** (GPU, 128×128, S=8, K=3, AdamW(2e-4, wd=5e-4) — optimiseur
    exact du notebook, pool t≥4 × 20 de 40 sims, probes hors échantillon sim 0098/0099) :
    loss 6.5 → **1.0** en 300 steps ; probe t=30 RMSE/std 1.03 → **0.86**, probe t=50 1.05 → **0.78**
    (R² ≈ 0.4 déjà, descente continue). Coût mesuré : ~69 ms/step en régime établi.

  #### Fix appliqué (config notebook uniquement — aucun changement de code)

  `notebooks/training_INR_coral_PDEBench.ipynb` :
  - **`min_id = 4`** dans les deux sections (`pretraining` et `fulltraining`) : exclut t=0..3, le seul
    régime haut-amplitude (t≥4 : std ∈ [0.041, 0.069], facteur ~1.7 — bande homogène).
  - **`scale = 20.0`** dans `ds_cfg` (≈ 1/std des frames t≥4) : toutes les cibles deviennent O(1),
    ce qui aligne `inner_lr = 0.01` sur l'α_inner du papier CORAL (données normalisées).
  - **`n_samples = 400`** en pretraining (était 40) : ~588 steps outer/époque → ~176 k updates sur
    300 époques ≈ budget CORAL (~310 k) ; RAM OK (400 traj. ≈ 21 GB, machine à 124 GB).
  - `n_decode_samples = 8` conservé (validé dans l'A/B et la validation full-scale) — monter à 16–32
    si la VRAM le permet (gradient outer moins bruité ; CORAL : 64).

  #### Conséquences & gotchas

  - **Toutes les métriques sont désormais en espace ×20** : RMSE/loss du run ÷ 20 pour comparer aux
    runs bruts précédents. Les cellules de visualisation restent cohérentes (GT et prédiction issus
    du même dataloader).
  - **t=0..3 hors distribution** : le décodeur/encodeur ne les a jamais vus → en phase processeur et à
    l'éval, les codes des frames initiaux (seed de rollout) sont OOD ; les premières prédictions d'un
    rollout peuvent être dégradées. Si ça gêne à l'éval : évaluer avec un dataset config `min_id=4`
    aussi (`pynop-eval`).
  - **Durée estimée** phase 1 : ~4–10 h selon l'overhead de dataloading (69 ms/step en régime établi ;
    le run précédent faisait ~280 ms/step avec loaders). Phases 2–3 plus coûteuses par step
    (auto-décodage des B×T snapshots / rollout) — prévoir un run multi-jours pour les 3 phases.
  - Les configs CLI (`model_INR_coral_*.json` + `training_PDEBench.json`) n'ont **pas** été modifiées :
    si on repasse par le driver, appliquer les mêmes valeurs (min_id=4, scale=20, n_samples=400).

  #### Prochaines étapes

  - Relancer la phase 1 du notebook avec la nouvelle config ; surveiller `val_RMSE` (doit descendre
    nettement sous ~0.8 en espace ×20 sur les premiers dizaines d'époques — sinon re-diagnostiquer)
    et la cellule de visualisation auto-décodeur après le run.
  - Si convergence : enchaîner phases 2–3 (mêmes `min_id`/`scale`) puis évaluer un rollout complet.

  ### 37. INR phase 1 — test d'overfitting à `n_samples=40` : diagnostic du « plateau » et de la prédiction constante (notebook, run `INR_coral_20261104-185506`)

 #### Demande

Run relancé avec **`n_samples=40` volontaire** en pretraining (au lieu des 400 du fix §36) :
critère « si le modèle n'arrive pas à overfitter un petit dataset, il n'a aucune chance sur un
plus grand ». Symptômes observés : loss en plateau très tôt + la visualisation auto-décodeur
(cellule phase 1) prédit « à peu près la même image » pour toutes les frames.

 #### Ce que montrent les logs du run (300 époques, ~52 steps outer/époque ≈ 15,5 k updates)

- **train RMSE** : 1.02 → 0.41 (ép. 5) → 0.19 (ép. 300). Le modèle **apprend** — pas de
  stagnation à E[u²] comme avant §36. Le « plateau très tôt » = atteinte du plafond de qualité
  du fit en ~5–10 époques, puis queue lente (0.22 → 0.19 sur les 250 dernières).
- **val RMSE** : 1.04 → min **0.83 (ép. 4)** → **0.92 (ép. 300)** — la validation se
  **dégrade** pendant l'entraînement (signature d'overfitting méta sur le pool étroit).
- Amplitudes : std par sim sur t=4..50 homogène partout (0.046–0.060, médiane 0.051) → pas de
  sim OOD en amplitude ; le gap val n'est pas un artefact d'échelle.

 #### Probes sur le checkpoint entraîné (`/tmp/kilo/probe_*.py`, GPU, espace ×20)

- **Atteinte du fit (GD lr=0.01 depuis z=0)** : frames train K=3 → RMSE 0.2–0.46 selon la frame
  (R² ≈ 0.95 en moyenne — le « plateau » est le plafond de la boucle interne, pas une boucle
  morte) ; sim val 0053 K=3 → **RMSE 0.85 (R² < 0)**, mais amélioration monotone avec K :
  0.77 (K10), 0.66 (K20), 0.53 (K100) — le bassin OOD est plus dur/loin, pas inaccessible.
- **Recuit du lr interne** (après K=3, lr→0.001 ×7..×20) : aucun gain sur train (point
  stationnaire atteint à |z*|≈0.24 dès K≈3), léger gain val (0.85 → 0.76). Le plafond n'est pas
  une oscillation de lr fixe.
- **Adam interne** (lr 0.01/0.005/0.003, jusqu'à K=200) : **pire que le GD brut** partout
  (train ~0.45 à K=200 vs 0.2 en GD K=3) — ne pas changer l'optimiseur interne.
- **Redémarrages aléatoires** (|z₀|=1/3/5 + raffinement GD) : rien ne bat le bassin z=0 sur les
  frames train → le minimum près de z=0 est le meilleur fit atteignable par cette famille.
- **Capacité de la famille** (poids SIREN gelés, modulation libre optimisée directement, 3 k pas
  Adam) : shifts seuls plafonnent à RMSE ~0.62/0.33 (frames t=5/t=20), scales+shifts ~0.52/0.21 —
  la famille de modulation est le goulot, pas la boucle interne. Un SIREN **plein** (tous poids
  libres, init fraîche) atteint R² ≈ 0.96 sur une frame en 5 k pas → les champs sont
  représentables ; c'est l'espace de modulation qui borne la fidélité par fonction.

 #### Conclusion — pas de bug : overfitting méta attendu à ce budget

- L'architecture est **fidèle aux défauts officiels CORAL** (`coral/siren.py` vérifié en ligne) :
  `modulate_scale=False, modulate_shift=True`, film net linéaire (`num_layers=1`) → famille de
  modulation = sous-espace affine de 384 shifts (3 couches cachées × 128), quel que soit le code
  plat 8192-d. Ce n'est pas un écart à la référence.
- À `n_samples=40` (~5 % du budget outer CORAL, ~15 k updates vs ~310 k) : (a) le décodeur
  devient « fitable » pour les 36 sims train (R² ≈ 0.95 en K=3 pas — l'overfit test **passe au
  sens du protocole** : phase 1 n'est pas un fitting supervisé direct, c'est de la
  méta-apprentissage de la fitabilité) ; (b) la fitabilité rapide ne généralise PAS aux sims non
  vues (val R² < 0 en K=3) — comportement attendu d'un méta-apprentissage sur pool étroit, pas un
  défaut du code. La cellule de visualisation phase 1 utilise une sim **val** (`val_ids[2]` =
  0053) : c'est donc le cas non-vu qu'on regarde, et c'est là que ça doit être faible à ce budget.

 #### Options (décision utilisateur — aucune n'a été appliquée)

1. **Accepter la qualité phase 1 et valider le pipeline** : enchaîner phases 2–3 sur le petit
   pool (peu coûteux) pour vérifier bout-en-bout, puis remonter à `n_samples=400` (§36).
2. **Retrainer phase 1 au budget validé §36** (`n_samples=400`, ~176 k updates, ~4–10 h) — le
   gap val devrait se réduire (diversité de tâches), c'est la voie CORAL.
3. **Famille plus riche** (départ de la référence CORAL, retrain phase 1 requis) :
   `film_num_layers≥2` (modulation non linéaire en z — aujourd'hui le code 8192-d est projeté
   linéairement sur 384 directions) et/ou `modulate_scale=True`. À tester en A/B court avant un
   run complet ; gain incertain (probe 5 : scales+shifts seulement marginalement mieux que shifts
   seuls, mais avec des poids méta-entraînés pour shifts-only).

 #### Gotchas de diagnostic (pour ne pas re-diagnostiquer)

- Les métriques `RMSE_epoch`/`val_RMSE_epoch` du CSV sont sur **des lignes différentes** par
  époque (fusionner par clé `epoch`) ; les lignes step ont des cellules vides.
- Le sampler train du dataloader n'est **pas seedé** dans le notebook → `next(iter(loader))`
  donne un batch différent à chaque run (les probes doivent prendre des indices explicites).
- Dans une boucle GD « print par pas », le RMSE affiché au pas k est celui de z^{k−1} (avant
  mise à jour) — calculer la métrique finale sur un decode frais de z* après les K mises à jour.

  ### 39. INR phase 1 — run complet `n_samples=400` : stagnation val à ~0.83, hétérogénéité d'amplitude résiduelle du pool + bug d'échelle des visualisations (`notebooks/training_INR_coral_PDEBench.ipynb`)

 #### Demande

 Le dernier run lancé (post-§36/§37/§38 : `n_samples=400`, `film_num_layers=2`, interrompu à
 l'époque 248/300 ≈ 143 k updates) « stagne toujours » et la visualisation auto-décodeur montre que
 « le modèle prédit toujours la même image ». Vérifier les paramètres du notebook.

 #### Diagnostic (preuves)

 **Run analysé** : `INR_coral_20261104-235539/autoencoder` (249 époques, 575 steps/époque ≈ 143 k
 updates ; n_decode_samples=32 confirmé par l'échelle de la loss à l'init).
 - train RMSE : 1.71 → 0.57 — descente continue mais très lente (~0.0002/époque sur les 128 dernières).
 - val RMSE : 1.63 → min **0.779 (ép. 10)** → 0.833 (ép. 248) — plate depuis l'époque ~10 avec légère
   dégradation = overfitting lent du pool train. Le critère §36 (« descendre nettement sous ~0.8 sur les
   premiers dizaines d'époques ») est atteint à la limite (0.78) puis plus rien.

 **Bug de visualisation — cause directe du « même image »** : la cellule phase 1 chargeait la trajectoire
 via `get_simulation_by_id` = données **BRUTES**, alors que le modèle est entraîné en espace ×20. Vérifié
 empiriquement (checkpoint du run, frames t=10..17 de sim 0363) :
 - cibles brutes (std 0.042) → corr hors diagonale entre prédictions = **+0.999**, RMSE ≈ 0.076 > std
   (R² < 0) : K=3 pas de GD ne déplacent pas assez le code pour une cible 20× plus petite que la
   distribution d'entraînement → image quasi identique pour toutes les frames. C'est ce qu'a vu l'utilisateur.
 - cibles ×20 (espace training) → corr hors diagonale +0.995, **mais** les cibles elles-mêmes sont à 0.99
   de corrélation (frames consécutifs d'une même trajectoire) — comportement normal, pas un bug.
 - **Fix appliqué** : la cellule utilise désormais `val_dl.dataset.load_trajectory(sample_id)` (même
   normalisation shift/scale que l'entraînement). Les cellules phases 2–3 consomment le même `traj` →
   corrigées d'un coup.

 **Hétérogénéité d'amplitude résiduelle du pool t≥4 — cause de la stagnation** : profil mesuré sur 20 sims
 train (espace ×20). L'hypothèse §36 « bande homogène, std(t≥4) ∈ [0.041, 0.069] » était fausse pour les
 temps tardifs :
 - std croît de **0.8 (t=4..10) à ~2.5 (t≈100)** — facteur ~3 ; la moyenne dérive vers **-1.2** à t≥80.
 - Part d'énergie du pool t≥4 : [4,20) ≈ 4.6 %, [20,50) ≈ 14 %, [50,80) ≈ 34 %, **[80,101) ≈ 47 %** —
   ~81 % de l'énergie est dans les frames t≥50 (std ≥ 1.3).
 - **Qualité par frame** (checkpoint du run, K=3 depuis z=0, les 2 canaux) : R² croît monotone avec
   l'amplitude — t=6 : **R² ≈ 0** (+0.14 ch0 / −0.02 ch1), t=20 : 0.4–0.5, t=39 : 0.55–0.74, t=74 :
   0.69–0.81, t=99 : **0.74–0.83**. Les frames bas-amplitude sont quasi ignorées par le méta-apprentissage
   (loss outer sommée = pondérée en énergie), alors que §37 montre qu'un fit direct de la famille atteint
   R²~0.55 dès t=5 → écart réel, pas un plafond de capacité.
 - Cohérence des métriques : val RMSE loggée 0.83 reproduite par le step de validation du wrapper sur les
   mêmes batches (0.80–0.82) et par probes frame à frame (~0.85 en moyenne).

 **Ce qui n'est PAS la cause** :
 - Budget/scheduler : val plate depuis l'époque ~10 → plus d'époques ne casseront pas le plafond (la LR
   OneCycleLR est déjà tombée à ~7e-6 en fin de run ; CORAL ≈ 310 k updates vs nos 143 k, mais la
   stagnation précède largement ce manque).
 - Boucle interne : K=3→40 ne change rien (RMSE saturé dès K≈3), α>0.01 diverge — re-confirmé sur ce
   checkpoint (§37).
 - Effondrement du décodeur en une image unique : entre frames de sims différents, corr(pred_i,pred_j) ≈ 0
   et |z*| ≈ 0.25 → le décodeur produit bien des images distinctes ; c'est la qualité qui est médiocre
   (hors bug d'échelle ci-dessus).

 #### Décision requise (aucun changement appliqué hors fix visualisation)

 1. **A — Standardisation par frame** (stats dataset `mean_t`/`std_t` par index temporel, calculées sur le
    split train) : toutes cibles O(1) centrées → conditions CAVIA propres, garde tout le range t∈[4,100] ;
    le modèle prédit des champs standardisés (dénormer à l'éval avec les stats connues). Changements code :
    dataloader + notebook (+ eval si on veut des métriques en espace brut).
 2. **B — `max_id=50`** (config seule) : restaure la bande homogène d'origine §36 (std 0.8→1.34, ratio
    énergie ~1.6) ; perd les temps tardifs pour le rollout phase 3. Retraining phase 1 (~4 h) pour valider
    le diagnostic avant d'investir dans A.
 3. **C — Pondération relative de la loss** (poids `1/E[u²]` par échantillon, inner + outer) : garde l'espace
    absolu ; déviation non testée de la convention CORAL.

 Levier secondaire orthogonal (§37 option 3) : `modulate_scale=True` pour élargir la famille de modulation
 (plafond R²~0.85–0.9 en shifts-only, même bien méta-entraîné).

 #### Gotchas de diagnostic (pour ne pas re-diagnostiquer)

 - Probes frame à frame : `decode_only(z, coords)` renvoie `(B, H*W, C)` — pour un champ `(C,H,W)` complet
   utiliser `.reshape(1, H, W, -1).permute(0, 3, 1, 2)[0]` ; un `.reshape(H, W, -1).permute(2, 0, 1)[0]`
   silencieux donne le **canal 0 seul** (et `[0]` sur `(C,H,W)` broadcaste mal si comparé à une cible 3-D).
 - `get_simulation_by_id` (`notebooks/utils.py`) renvoie les données **brutes** — toute cellule qui l'utilise
 pour alimenter un modèle doit appliquer la même normalisation que le dataloader (ou passer par
 `dataset.load_trajectory`).

### 40. INR — refonte mono-phase : encodeur explicite window/perceiver + décodeur à modulation locale (`pynop/models/INR.py`, `pynop/core/blocks.py`, `pynop/training/lightning_model.py`, `pynop/training/train.py`, `configs/`, `tests/`)

**Contexte** : après les résultats négatifs du protocole multi-phasé (§31–§39 — stagnation CAVIA à
E[u²], diagnostic final = reachabilité de la famille décodeur sous K pas de GD depuis z=0, Option C
négative) et l'analyse du plafond de capacité du FiLM global (§29 : avec un FiLM global, la famille
représentable est bornée par hidden×n_couches×{scale,shift}, **indépendant de M·d**), décision de
refondre l'INR en entraînement direct mono-phase avec (a) un encodeur réseau explicite et (b) une
modulation **locale** du décodeur qui lève le plafond K.

#### Nouvelle architecture (`pynop/models/INR.py`)

- **Encodeur `INREncoder`** — 2 modes (`encoder_mode`) :
  - `"window"` (défaut config) : downsampling MSSWINNO-style — lifting linéaire par pixel
    `(B,C,H,W) → (B,H·W,d)` + RMSNorm, PE adaptatif des coordonnées spatiales (mixer concat), puis
    `WindowCrossAttention` sur une grille `window_grid=(nw_h,nw_w)` avec `m=window_queries` queries
    locales par fenêtre → M = nw_h·nw_w·m² tokens. Config : 8×8, m=1 → M=64 (fenêtres 16×16 à res 128).
  - `"perceiver"` : M queries globales apprenables `(1,M,d)` init `randn*0.02`, **sans PE**
    (spécialisation par contenu, Perceiver canonique), cross-attention sur tous les tokens spatiaux.
  - Sortie des deux modes : M tokens × d ordonnés **row-major** sur la grille latente 2-D `latent_grid`
    (window : gh=nw_h·m ; perceiver : carré √M ou explicite) — récupérable pour RoPE dynamique et PE du
    décodeur. Contraintes vérifiées à la construction (`ValueError` si grille/token counts incohérents) +
    `ValueError` au forward si résolution non divisible par `window_grid`.
- **Dynamique** : stack de `num_blocks` × `TransformerBlock` unifiés en espace token (B, M, d), RoPE
  optionnel (`dynamics_rope`, coordonnées des cellules latentes dans [-1,1]² via `_latent_coords`).
- **Décodeur — modulation locale** (`SirenBlock(modulation="local")`, `core/blocks.py`) : style Perceiver.
  Pour chaque point de requête x_q (grille H×W) : cross-attention Q=PE(x_q), K/V=z (les M tokens,
  projetés en d) → code local c(x_q) ∈ ℝ^d ; FiLM sur ce code local à travers le backbone SIREN
  (`film_hidden_dim`, `film_num_layers` — même `LatentToModulation` que §29 mais appliqué **par point**).
  La modulation varie donc par point via c(x_q) → lève le plafond K du FiLM global (§29) : la capacité est
  liée à M·d via le champ de modulations spatial. Contrainte `token_dim % (2*in_ch)==0` ; head FiLM init
  `trunc_normal(1e-2)` + biais nul → modulation ≈ identité au départ (stabilité d'init).
- Invariance de résolution conservée : encodeur divisibilité par fenêtre, décodeur sur coordonnées
  normalisées [-1,1]².

#### Simplification entraînement — mono-phase standard

- L'INR s'entraîne comme n'importe quel modèle du dépôt via `MultiStepNOModel` (fenêtrage temporel,
  curriculum AR, losses configurées DWMSE+Spectral+Sobolev) — plus de wrapper dédié, plus de protocole
  multi-phasé, plus d'autodécodage. Config unique : `configs/model_INR.json` + `training_PDEBench.json`,
  driver classique `python -m pynop.training.train ... [--pretrain]`.

#### Suppressions (nov. 2026)

Classe `CoralINR` ; wrappers `INRModel`/`CoralINRModel` + dispatch `_is_inr`/`_is_coral_inr`
(`lightning_model.py`, `train.py`) ; module `pynop/training/train_inr.py` + entry point
`pynop-train-inr` + flag `--phases` (+ re-export PEP 562) ; configs `model_INR_coral_*` /
`model_INR_classical_*` / `training_INR*.json` ; notebooks `training_INR_{coral,classical}_PDEBench.ipynb` ;
`scripts/diag_inr_autodecode.py` ; `tests/test_coral_inr.py`. ⚠️ **Breaking** : les checkpoints INR/CoralINR
anciens (attention Galerkin, encodeur auto-décodage) ne se chargent plus — runs expérimentaux, acceptable.

#### Validations

- **43 tests unitaires** (`tests/test_inr_model.py` + `tests/test_siren_block.py`) : encodeurs window/perceiver
  (shapes, ordering row-major via tagger de tokens, invariance résolution, erreurs), dynamique RoPE, décodeur
  local mode (structure, shapes, identité à token nul, flux gradients, erreurs), modèle complet (build, forward,
  cond, backward). Suite complète : **416 passed**.
- **Smoke GPU PDEBench RD** (`configs/model_INR.json`, pool 8 sims, 2 époques, AR≤4) : build 1.4 M params,
  ~4.7 it/s sur A6000 ; loss epoch avg 1.54 → 0.96, RMSE_epoch 2.1e-3 → 1.9e-3 ; `last.ckpt` sauvegardé.
  Eval rollout complet (`pynop-eval`, split val) : chargement strict OK, R²=0.51 / nRMSE=0.64 après ~126 pas —
  drift AR attendu le long de la trajectoire (nRMSE 0.09 @t=10 → 0.80 @t=49).

#### Décisions & gotchas

- **Pourquoi abandonner le méta-apprentissage** : le goulot identifié §39 n'est pas l'entraînement mais la
  reachabilité de la famille décodeur sous K pas GD depuis z=0 — un encodeur réseau entraîné end-to-end
  contourne ce problème (les codes ne sont plus optimisés par GD interne, ils sont prédits) et supprime le
  coût VRAM CAVIA (~0.65 GB/sample à 128²). L'historique complet des diagnostics reste dans §34–§39.
- **Modulation locale vs globale** : la variante globale (port CORAL, `modulation="global"`) est conservée
  dans `SirenBlock` pour compatibilité/ablation ; l'INR utilise `"local"`. Coût local : cross-attn
  O(M·d+d²) par point de requête (~25 % du SIREN à 128²/M=64/d=128) + FiLM head partagé.
- **Utilitaires conservés sans consommateur** : `SnapshotDataset`/`snapshot_mode=True` et le mode slices
  aléatoires (`n_slices`) de `build_dataloaders` (§35) restent fonctionnels et testés — plus aucun modèle du
  dépôt ne les consomme après la refonte.
- **Prochaine étape** : entraînement réel PDEBench (protocole standard), A/B encodeur `"window"` vs
  `"perceiver"`, comparaison R²/nRMSE aux autres modèles du dépôt sur le même dataset.

### 41. `CiaoSRUpsampler` — vérification + passage SDPA (`pynop/core/blocks.py`, `tests/test_ciao_sr_upsampler.py`)

**Contexte** : nouveau bloc intégré par l'utilisateur, destiné à remplacer
`BlockCrossAttentionUpsampler` dans SWINNO/MSSWINNO. Chaque pixel de sortie attend sur un voisinage
K×K de tokens latents (softmax non-trivial, agrégation content-adaptive), avec query enrichie d'un PE
de Fourier encodant la position relative intra-cellule + la taille de cellule `(1/M2, 1/M1)`
(invariance d'échelle) ; `output_coords` optionnel → super-résolution à échelle arbitraire sans
réentraînement. Contrat drop-in : même signature `(z_grid [B,M1,M2,D], shortcut [B,H,W,C])`,
channels-last, résidu + MLP.

**Vérification de la logique** :
- `_fourier_pe` (`[...,C] → [..., C·2·n_bands]`, `pe_dim` cohérent avec l'entrée de `q_proj`) : OK.
- `_extract_patches` (replicate padding + `F.unfold` : un patch K×K **centré** par cellule, split des
  canaux `view(B,D,K²,L)` conforme au layout column-major d'unfold, ordre row-major des cellules
  cohérent avec `flat_cell = cell_y·M2+cell_x`) : OK — validé par test (token central du patch = la
  cellule elle-même ; padding replicate aux bords).
- Gather chunké par indexation avancée (`patches[b_idx[:,None].expand(B,Nc), flat_cell[:,sl]]`),
  structure résidu + MLP identique à `BlockCrossAttentionUpsampler` : OK.
- **Bug corrigé — clamp du mapping de coordonnées** : la borne haute `clamp(0, M - 1 - 1e-6)`
  repoussait toute coordonnée continue dans `[M-1, M)` (toute la dernière ligne/colonne latente) vers
  la cellule `M-2` avec position relative ≈ 1. Affectait aussi le chemin grille régulière par défaut :
  W=64/M2=8 → ~8 dernières colonnes de sortie mal mappées (voisinage K×K décalé d'une cellule à
  gauche). Fix : `clamp(0, M - 1e-6)` — `[M-1, M)` mappe sur la dernière cellule avec sa vraie
  position relative ; seules les coordonnées ≥ 1.0 sont pincées sur la cellule bord. Le mapping est
  extrait dans `_cell_coordinates` (testable) + test de régression dédié.

**Passage SDPA** (`_cross_attend`) : matmul/softmax/matmul manuels remplacés par
`F.scaled_dot_product_attention(q, k, v, scale=self.scale)` (convention du repo, cf. `WindowAttention`).
Pas de masque nécessaire (padding replicate → les K² clés sont toujours valides).
- ⚠️ **Gotcha — les backends fusionnés SDPA rejettent les entrées 5-D** : le layout `[B, h, Nq, 1, d]`
  tombait **silencieusement** sur le backend math (vérifié A6000 / torch 2.14+cu130 : flash et
  mem-efficient échouent « No available kernel » pour tout shape 5-D — y compris self-attention avec
  Lq=Lk=9 — alors que les shapes 4-D passent). Fix : plier `(B, Nq)` dans le batch → cross-attention
  4-D standard `[B·Nq, h, 1, d]` × `[B·Nq, h, K², d]`. En fp32 (mode d'entraînement du repo) c'est le
  backend math de toute façon — calcul identique à l'implémentation manuelle ; le gain ne se voit qu'en
  bf16/fp16 sur GPU. Test de régression sous contexte `sdpa_kernel(FLASH_ATTENTION)` (CUDA/bf16).

#### Optimisation mémoire — attention groupée par cellule (suite)

Question posée : `F.unfold` crée-t-il un grand tenseur ? Analyse : **non** — l'output d'unfold est
`[B, M1·M2, K², D]` sur la grille *latente* (petite par design : ~5 MB pour 16×16/D=128). Le vrai
goulot était le gather **par pixel** de `forward` (`[B, H·W, K², D]`, ~0.9 GB à 256²/D=128 sans
chunking) — ce que bornait `chunk_size`.

Refonte : sur grille régulière à ratio entier (le cas SWINNO/MSSWINNO), les r² pixels d'une cellule
partagent le **même** voisinage K×K → `_attend_cell_grouped` regroupe les queries par cellule et
projette les clés/valeurs **une fois par cellule** (`B·M1·M2·K²·D`, ~5 MB) au lieu d'une fois par
pixel : pic mémoire divisé par le ratio de sur-échantillonnage au carré, **plus aucun chunking
nécessaire** sur ce chemin. `forward` dispatche : groupée si `output_coords is None` et
`H%M1==0 and W%M2==0 and H>=M1 and W>=M2`, sinon `_attend_gathered` (ancien chemin chunké, conservé
pour coords arbitraires / ratios non entiers). Les deux chemins sont mathématiquement identiques par
query (indépendance) — validé par test d'équivalence. `_cross_attend` unifié en primitive
« chaque élément de batch attend sur ses propres clés » (`q [Bp, Nq, D]`, `kv_src [Bp, K2, D]`) —
layout 4-D standard SDPA, plus besoin du trick Lq=1.

**Validations** : 20 tests unitaires (`tests/test_ciao_sr_upsampler.py`) — validation init (neighbor_k
impair, divisibilité têtes), mapping de coordonnées (régression clamp, clamp hors-borne, encodage taille
de cellule), extraction des patches (centrage, padding replicate), fidélité SDPA vs référence manuelle +
backend fusionné CUDA, **équivalence groupée/gather** + **pic mémoire CUDA** (groupée économise >100 MB à
128²/D=128), forward (shapes, résolutions **non divisibles** — pas d'exigence H%M1==0, coords arbitraires,
défaut == centres de pixels explicites, chunké == non-chunké, flux gradients). Suite complète :
**436 passed**. GPU A6000 : forward+backward fp32 256×256 OK sur les deux chemins (groupée sans chunking ;
gather avec `chunk_size=4096`), grads finis.

**État** : bloc vérifié et prêt ; câblage fait dans §42.

### 42. Câblage `CiaoSRUpsampler` dans SWINNO/MSSWINNO (`pynop/models/SWIN.py`, `configs/`, `tests/test_swin_ciao_upscaler.py`)

**Contexte** : suite de §41 — intégrer le bloc vérifié comme **option**, en conservant la rétro-compatibilité
(par défaut on n'utilise pas ce bloc pour ne pas casser les anciennes configs). Deux points d'intégration.

**MSSWINNO / `MultiscaleCADecoder`** : nouvelle option `upscaler_type` (défaut `"block"` =
`BlockCrossAttentionUpsampler`, rétro-compatible) ou `"ciao"` (`CiaoSRUpsampler`) — appliquée à **chaque** stage
du décodeur. Type inconnu → `ValueError`. Knobs ciao threadés : `neighbor_k` (défaut 3, impair),
`n_fourier_bands` (défaut 16) ; ignorés en mode `"block"`. Contrat drop-in respecté : même appel
`upscaler(z, shortcut)` dans `MultiscaleCADecoder.forward`. Les ratios de sur-échantillonnage du décodeur sont
entiers → le chemin **groupé par cellule** est utilisé (pas de chunking).

**SwinNO** : SwinNO ne fait pas de downsampling → pas de stage d'upsampling à remplacer. Nouvelle option
`ciao_head` (défaut `False`) qui ajoute un head `CiaoSRUpsampler(latent_dim=D, shortcut_dim=D)` **après la pile
Swin et avant `out_proj`**. Comme il n'y a pas de grille basse résolution à inverser, le bloc tourne en **1:1
(pas d'upsampling)** : chaque pixel de sortie attend sur un voisinage K×K des tokens latents pleine résolution
(mixing local content-adaptive), avec les **features d'input liftées** (`x_input`, post-mixer) comme
shortcut/résidu. `out_proj` (inchangé) projette ensuite D → out_channels — même pattern que le décodeur MSSWINNO
où l'upscaler opère en espace latent. `ciao_head=False` → `self.ciao_head = None`, pas de paramètre ajouté,
**state-dict identique** (rétro-compatibilité checkpoints).

**Configs** : deux nouvelles configs A/B — `model_SwinNOx4_ciao.json` (basée sur SwinNOx4 + `ciao_head: true`) et
`model_MSSwinNOv2_ciao.json` (basée sur MSSWinNOv2 + `upscaler_type: "ciao"`). `neighbor_k`/`n_fourier_bands`
laissés aux défauts.

**Validations** : 17 tests (`tests/test_swin_ciao_upscaler.py`) — SwinNO : absence du head par défaut (pas de clés
`ciao_head.*`), shape forward, le head modifie bien la sortie (branche vivante), flux gradients input + head,
invariance de résolution, rejet `neighbor_k` pair ; MSSWINNO : upscaler `"block"` par défaut (state-dict sans ciao),
`"ciao"` → tous les stages sont des `CiaoSRUpsampler`, type invalide rejeté, forward+grads, block vs ciao diffèrent à
poids partagés ; build via `build_model` des deux configs + forward. Suite complète : **453 passed**. GPU A6000 :
forward+backward fp32 64×64/B=2 sur les deux configs — grads finis, upscalers ciao du décodeur reçoivent bien des
gradients (vérifié par sous-module).

**État** : câblage terminé et validé. Reste l'**A/B à l'entraînement** PDEBench pour mesurer le gain réel du voisinage
K×K content-adaptive vs l'attention par cellule unique (`model_SwinNOx4_ciao` vs `SwinNOx4`, `MSSwinNOv2_ciao` vs
`MSSwinNOv2`).


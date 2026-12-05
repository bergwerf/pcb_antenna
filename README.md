# Multi-GHz PCB Trace Antennes — 3D FDTD Ontwerp, Optimalisatie & Productiepakket

Een volledig reproduceerbare elektromagnetische ontwerppijplijn voor **multi-GHz PCB trace-antennes**: van analytisch RF-voorontwerp en een gevalideerde **3D Graded-Mesh FDTD Maxwell-solver** (C++17 + OpenMP) tot geautomatiseerde geometrie-optimalisatie, FR-4 vs. Rogers-verliesanalyse, Touchstone S-parameters, onafhankelijke openEMS-kruisvalidatie en direct produceerbare **KiCad 8 + Gerber RS-274X + Excellon**-productiebestanden.

---

## Overzicht van de twee ontwerpen

| Kenmerk | Ontwerp 1 — 2,45 GHz IFA | Ontwerp 2 — 5,80 GHz 2×1 Patch Array | Ontwerp 2b — Referentie RF-laminaat |
| :--- | :--- | :--- | :--- |
| **Topologie** | Planar Inverted-F Trace Antenne (IFA) | 2×1 Corporate-Fed Inset Microstrip Patch Array | 2×1 Corporate-Fed Inset Microstrip Patch Array |
| **Doelband** | 2,400 – 2,485 GHz (ISM / Wi-Fi / BLE) | 5,725 – 5,875 GHz (5,8 GHz ISM / C-band) | 5,725 – 5,875 GHz (5,8 GHz ISM / C-band) |
| **Substraat** | 2-laags FR-4, $h = 1{,}60\text{ mm}$, $\varepsilon_r = 4{,}40$, $\tan\delta = 0{,}020$ | 2-laags FR-4, $h = 0{,}80\text{ mm}$, $\varepsilon_r = 4{,}35$, $\tan\delta = 0{,}020$ | 2-laags Rogers RO4350B, $h = 0{,}508\text{ mm}$, $\varepsilon_r = 3{,}48$, $\tan\delta = 0{,}0037$ |
| **PCB-formaat** | $50{,}0 \times 32{,}0\text{ mm}$ | $66{,}0 \times 42{,}0\text{ mm}$ | $66{,}0 \times 42{,}0\text{ mm}$ |
| **Voeding** | 50 Ω CPWG ($W=1{,}79\text{ mm}, g=0{,}35\text{ mm}$) + 0402 $\pi$-netwerk | 50 Ω stam → symmetrische 100 Ω T-splitsing + Douville-James miter | 50 Ω stam → symmetrische 100 Ω T-splitsing + Douville-James miter |
| **Resonantie $f_0$ (3D FDTD)** | **2,435 GHz** | **5,810 GHz** | **5,805 GHz** |
| **Reflectiedemping $\|S_{11}\|$ @ $f_0$** | **−25,0 dB** (−24,5 dB @ 2,445 GHz) | **−26,5 dB** (−24,1 dB @ 5,80 GHz) | **−24,8 dB** (−24,6 dB @ 5,80 GHz) |
| **Slechtste $\|S_{11}\|$ in ISM-band** | **−18,8 dB** (VSWR ≤ 1,26:1) | **−10,5 dB** (VSWR ≤ 1,85:1) | **−9,2 dB** (hoger $Q$ door dunner laminaat) |
| **−10 dB Bandbreedte** | **310 MHz** (12,7%: 2,275–2,585 GHz) | **180 MHz** (3,1%: 5,720–5,900 GHz) | **135 MHz** (2,3%: 5,735–5,870 GHz) |
| **Ingangsimpedantie $Z_{\text{in}}$** | $56{,}3 + j0{,}5\,\Omega$ @ 2,445 GHz | $52{,}6 + j5{,}9\,\Omega$ @ 5,80 GHz | $45{,}2 + j2{,}9\,\Omega$ @ 5,80 GHz |
| **Directiviteit $D_{\max}$** | **2,65 dBi** | **9,51 dBi** | **9,86 dBi** |
| **Stralingsefficiëntie $\eta_{\text{rad}}$** | **89,6%** | **47,7%** (FR-4 diëlektrisch verlies!) | **58,8%** |
| **Gerealiseerde Gain $G_{\text{real}}$** | **2,16 dBi** | **6,28 dBi** | **7,54 dBi** (+1,26 dB t.o.v. FR-4) |
| **Bundelbreedte HPBW** | Omnidirectioneel (toroïdaal) | **50° (H-vlak array) / 90° (E-vlak)** | **50° (H-vlak array)** |
| **Productie & S1P** | [KiCad](pcb/ifa_2g45_fr4/ifa_2g45_fr4.kicad_pcb) · [Gerber ZIP](pcb/ifa_2g45_fr4/gerbers/ifa_2g45_fr4_gerbers.zip) · [Touchstone](data/ifa_2g45_fr4.s1p) | [KiCad](pcb/patch_array_5g8_fr4/patch_array_5g8_fr4.kicad_pcb) · [Gerber ZIP](pcb/patch_array_5g8_fr4/gerbers/patch_array_5g8_fr4_gerbers.zip) · [Touchstone](data/patch_array_5g8_fr4.s1p) | [Touchstone](data/patch_array_5g8_ro4350b.s1p) |

---

## 1. Fysische validatie van de 3D FDTD Maxwell-solver

Alle S-parameters, nabijvelden, oppervlaktestromen en 3D verre-veld stralingsdiagrammen komen uit een eigen C++17/OpenMP **3D Graded-Mesh FDTD-solver** ([`sim/fdtd_solver.cpp`](sim/fdtd_solver.cpp)) met 8-laags CPML-randvoorwaarden, semi-impliciete $50\,\Omega$ lumped-port, diëlektrische verliezen ($\sigma_d = \omega\varepsilon_0\varepsilon_r\tan\delta$) en een gesloten Huygens-box Near-to-Far-Field (NTFF) transformatie.

Ter verificatie draait [`sim/run_validation.py`](sim/run_validation.py) twee analytische referentietests:
1. **Halvegolf-dipool in vrije ruimte ($f_0 \approx 3{,}0\text{ GHz}$):** FDTD levert $R_{\text{in}} = 72{,}7\,\Omega$ (theorie: $73{,}1\,\Omega$), $D_{\max} = 2{,}16\text{ dBi}$ (theorie: $2{,}15\text{ dBi}$), $\eta_{\text{rad}} = 99{,}3\%$ en $P_{\text{ver}}/P_{\text{nabij}} = 1{,}001$.
2. **Oneindige 50 Ω microstriplijn op 0,80 mm FR-4 ($W = 1{,}52\text{ mm}$):** gemiddeld $48{,}8\,\Omega$ over 1,5–7,0 GHz tegen $50{,}15\,\Omega$ volgens Hammerstad-Jensen (max. afwijking $1{,}90\,\Omega$, $|S_{11}| < -36{,}1\text{ dB}$).

![Fysische validatie van de 3D FDTD-solver](docs/images/solver_validatie.png)

Meer theoretische achtergronden staan in [docs/ontwerp_methodiek.md](docs/ontwerp_methodiek.md).

---

## 2. Ontwerp 1 — 2,45 GHz Planar Inverted-F PCB Trace Antenne (IFA)

Een robuuste, breedbandige printantenne voor 2,4 GHz ISM (Wi-Fi / BLE / Zigbee / Thread) op goedkoop standaard 2-laags 1,6 mm FR-4. De kortsluit-stub en voedingsaftakking ($D_{\text{tap}} = 5{,}10\text{ mm}$) vormen samen een koperen autotransformator die de straler rechtstreeks op $50\,\Omega$ aanpast, zonder dat externe matching-componenten nodig zijn. Toch is op de 50 Ω CPWG-lijn een **0402 $\pi$-netwerk** (`C1`, `L1`, `C2`) opgenomen voor eventuele fijnregeling in een kunststof behuizing, samen met een **B.Cu anti-pad** onder de SMA-signaalpin en 59 GND stitching via's.

![2,45 GHz IFA PCB-layout en stackup](docs/images/ifa_2g45_layout.png)

### S-parameters, FR-4 $\varepsilon_r \pm 5\%$ tolerantie & Smith-kaart
Het eerste analytische voorontwerp ($L_{\text{arm}} = 22{,}5\text{ mm}, H = 7{,}2\text{ mm}$) resoneerde door randvelden en substraatbelasting 190 MHz te laag ($2{,}255\text{ GHz}$). De gesloten 3D FDTD Nelder-Mead-optimalisatie bracht de resonantie exact naar het midden van de ISM-band ($2{,}435\text{ GHz}$, $|S_{11}| = -25{,}0\text{ dB}$, bandbreedte $310\text{ MHz}$). Zelfs bij $\pm 5\%$ spreiding op de FR-4-permittiviteit ($\varepsilon_r = 4{,}18\text{ – }4{,}62$) blijft $|S_{11}| \le -14{,}7\text{ dB}$ over de volledige 2,40–2,485 GHz band.

![2,45 GHz IFA S11, VSWR en Smith-kaart](docs/images/ifa_2g45_s11_smith.png)

### Nabijvelden ($|E_z|, |\vec{J}_s|$) & Verre-veld Stralingspatroon
De 3D FDTD-veldkaarten tonen het klassieke $\lambda/4$-gedrag: maximaal elektrisch veld aan het open uiteinde van de arm en maximale oppervlaktestroom langs de kortsluit-stub én de bovenrand van het eindige massavlak. Omdat het stralende gedeelte boven een kopervrije GND-keepout ligt, blijven de FR-4 diëlektrische verliezen beperkt ($\eta_{\text{rad}} = 89{,}6\%$, gerealiseerde gain $2{,}16\text{ dBi}$).

![2,45 GHz IFA nabijvelden en stralingsdiagram](docs/images/ifa_2g45_velden_straling.png)

---

## 3. Ontwerp 2 — 5,80 GHz 2×1 Corporate-Fed Microstrip Patch Array

Een richtinggevoelige multi-GHz printantenne voor de 5,8 GHz ISM / C-band (5,725–5,875 GHz). Twee identieke inset-fed microstrip-patches (onderlinge hartafstand $S = 31{,}0\text{ mm} \approx 0{,}60\,\lambda_0$) worden in fase gevoed via een symmetrische $50\,\Omega \to 100\,\Omega \parallel 100\,\Omega$ T-splitsing met volgens Douville & James afgeschuinde 90°-bochten ($M = 88\%$). Door elke patch via zijn inset ($y_0 = 1{,}84\text{ mm}$) rechtstreeks op $100\,\Omega$ aan te passen ontstaat er geen staande golf op de voedingstakken.

Voor FR-4 is bewust gekozen voor **$h = 0{,}80\text{ mm}$** in plaats van 1,6 mm om oppervlaktegolf-verliezen en te brede voedingslijnen bij 5,8 GHz te vermijden. Daarnaast is hetzelfde array-ontwerp volledig geoptimaliseerd op **Rogers RO4350B ($h = 0{,}508\text{ mm}$, $\tan\delta = 0{,}0037$)** om de kwantitatieve afweging tussen kostprijs, bandbreedte en rendement scherp zichtbaar te maken.

![5,80 GHz 2x1 Patch Array PCB-layout en substraatvergelijking](docs/images/array_5g8_layout.png)

### S-parameters, FR-4 vs. Rogers RO4350B & Tolerantie-realisme
Waar het analytische Balanis-voorontwerp 220 MHz te laag uitkwam ($5{,}58\text{ GHz}$), corrigeert de 3D FDTD-optimalisatie zowel de resonantielengte ($L = 11{,}66\text{ mm}$) als de inset-diepte ($y_0 = 1{,}84\text{ mm}$) tot $|S_{11}| = -26{,}5\text{ dB}$ op $5{,}810\text{ GHz}$ met $180\text{ MHz}$ bandbreedte (dekt de volledige 150 MHz ISM-band).

De $\varepsilon_r \pm 5\%$ tolerantieband (oranje) laat ook eerlijk de keerzijde van goedkoop ongecontroleerd FR-4 op 5,8 GHz zien: een $\pm 5\%$ drift in $\varepsilon_r$ verschuift een resonerende patch $\pm 140\text{ MHz}$, wat bij een smalle 150 MHz band een merkbaar risico is. Op Rogers RO4350B ($\varepsilon_r = 3{,}48 \pm 0{,}05$, $\tan\delta = 0{,}0037$) is niet alleen de productiespreiding ruim $3\times$ kleiner, maar stijgt de gerealiseerde gain met **+1,26 dB** ($7{,}54\text{ dBi}$ t.o.v. $6{,}28\text{ dBi}$ op FR-4).

![5,80 GHz Patch Array S11, VSWR en Smith-kaart](docs/images/array_5g8_s11_smith.png)

### $\text{TM}_{010}$ Staande Golf, Stroomverdeling & Bundelvorming
In de nabijveldkaarten op 5,80 GHz is direct te zien dat beide patches exact in fase en met gelijke amplitude in de fundamentele $\text{TM}_{010}$-modus resoneren: $|E_z|$ is maximaal aan de boven- en onderrand met een scherpe nuldoorgang in het midden, terwijl $|\vec{J}_s|$ juist maximaal is in het midden van elke patch. In het verre veld versmalt de 2-element arrayfactor de bundel in het H-vlak (XZ) tot **50° HPBW** (tegen 90° in het E-vlak), goed voor **$D_{\max} = 9{,}51\text{ dBi}$** op FR-4 en **$9{,}86\text{ dBi}$** op RO4350B.

![5,80 GHz Patch Array nabijvelden en bundeldiagrammen](docs/images/array_5g8_velden_straling.png)

---

## 4. Productiebestanden (KiCad 8 + Gerber RS-274X + Excellon) & Verificatie

[`pcb/generate_pcb.py`](pcb/generate_pcb.py) vertaalt de EM-geoptimaliseerde afmetingen rechtstreeks naar KiCad 8/9-projecten en RS-274X Gerber + Excellon-productiesets — inclusief soldeermasker-keepouts boven de stralers (voor ENIG-afwerking), Douville-James bochtafschuiningen, B.Cu SMA anti-pads en GND stitching via's.

Onderstaande afbeelding is gerenderd door een onafhankelijke RS-274X/Excellon-parser ([`pcb/verify_pcb_outputs.py`](pcb/verify_pcb_outputs.py)) **rechtstreeks uit de gegenereerde productie-Gerbers** (`.gtl`, `.gbl`, `.gts`, `.gto`, `.gm1`, `.drl`):

![Onafhankelijke RS-274X Gerber- en Excellon-verificatie](docs/images/gerber_verificatie.png)

Zie [docs/fabricage_en_vna_gids.md](docs/fabricage_en_vna_gids.md) voor bestelinstructies (JLCPCB / Eurocircuits), VNA port-extension, mantelstroom-onderdrukking en $\pi$-netwerk tuning op de Smith-kaart.

---

## 5. Repository-structuur & Zelf draaien

```text
.
├── README.md                              # Dit overzicht
├── Makefile                               # Bouw- en simulatiecommando's
├── requirements.txt                       # Python-afhankelijkheden (numpy, scipy, matplotlib)
├── docs/
│   ├── ontwerp_methodiek.md               # RF-theorie, FDTD-formalisme & validatie
│   ├── fabricage_en_vna_gids.md           # PCB-fabricage, ENIG/masker-keepout & VNA-meetgids
│   └── images/                            # Alle gegenereerde grafieken, veldkaarten & Gerber-renders
├── sim/
│   ├── fdtd_solver.cpp                    # 3D Graded-Mesh FDTD Maxwell-solver (C++17 + OpenMP)
│   ├── fdtd_wrapper.py                    # Python-interface, graded-mesh generator & FFT/NTFF
│   ├── rf_analytics.py                    # Hammerstad-Jensen, CPWG, Balanis, Douville-James, Touchstone
│   ├── run_validation.py                  # Validatiebench: λ/2-dipool & 50 Ω microstriplijn
│   ├── design_ifa_2g45.py                 # 2,45 GHz IFA: 3D FDTD-optimalisatie & tolerantie-analyse
│   ├── design_patch_array_5g8.py          # 5,80 GHz 2×1 Patch Array: FR-4 vs. Rogers RO4350B
│   ├── export_openems.py                  # Exporteert identieke geometrie naar openEMS
│   ├── openems_ifa_2g45.py                # Standalone openEMS kruisvalidatie-script (IFA)
│   └── openems_patch_array_5g8.py         # Standalone openEMS kruisvalidatie-script (Patch Array)
├── pcb/
│   ├── generate_pcb.py                    # KiCad 8 + RS-274X Gerber + Excellon generator
│   ├── verify_pcb_outputs.py              # Onafhankelijke Gerber/Excellon/KiCad-verifier
│   ├── ifa_2g45_fr4/                      # KiCad-project, Gerber ZIP & BOM/stackup (2,45 GHz IFA)
│   └── patch_array_5g8_fr4/               # KiCad-project, Gerber ZIP & BOM/stackup (5,80 GHz Array)
└── data/
    ├── ifa_2g45_fr4.s1p                   # Touchstone S11 (1,5–3,5 GHz)
    ├── patch_array_5g8_fr4.s1p            # Touchstone S11 (4,5–7,0 GHz, FR-4)
    ├── patch_array_5g8_ro4350b.s1p        # Touchstone S11 (4,5–7,0 GHz, Rogers RO4350B)
    ├── ifa_2g45_results.json              # Alle geoptimaliseerde parameters & EM-kerncijfers
    └── patch_array_5g8_results.json       # Alle geoptimaliseerde parameters & EM-kerncijfers
```

### Volledige pijplijn reproduceren (Linux / macOS met `g++` + Python 3.10+)

```bash
# 1. Compileer de C++17/OpenMP 3D FDTD-solver
g++ -O3 -std=c++17 -fPIC -shared -fopenmp -march=native -o sim/libfdtd.so sim/fdtd_solver.cpp

# 2. Valideer de solver tegen analytische referentiemodellen (~3 sec)
python3 sim/run_validation.py

# 3. Draai EM-optimalisatie & 3D NTFF-simulaties
python3 sim/design_ifa_2g45.py
python3 sim/design_patch_array_5g8.py

# 4. Genereer en verifieer KiCad-, Gerber- en openEMS-bestanden
python3 pcb/generate_pcb.py
python3 pcb/verify_pcb_outputs.py
python3 sim/export_openems.py
```

Voor onafhankelijke kruiscontrole met [openEMS](https://openems.de) kunnen `sim/openems_ifa_2g45.py` en `sim/openems_patch_array_5g8.py` rechtstreeks worden gedraaid.

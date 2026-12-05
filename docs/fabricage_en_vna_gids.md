# Fabricage- & VNA-Meetgids voor Multi-GHz PCB-Antennes

Deze praktijkhandleiding vat de kritische productie-eisen en lab-meetprocedures samen om de gesimuleerde prestaties ook daadwerkelijk op de werkbank met een VNA (zoals een LibreVNA, NanoVNA V2 Plus4, LiteVNA 64 of een lab-VNA) te reproduceren.

---

## 1. Bestelinstructies voor de PCB-fabrikant (JLCPCB / Eurocircuits / PCBWay)

In `pcb/ifa_2g45_fr4/gerbers/` en `pcb/patch_array_5g8_fr4/gerbers/` staan kant-en-klare RS-274X Gerber- en Excellon-boorbestanden (inclusief `.zip`-archief). Let bij het bestellen op de volgende punten:

| Instelling | 2,45 GHz IFA (`ifa_2g45_fr4`) | 5,80 GHz Patch Array (`patch_array_5g8_fr4`) |
| :--- | :--- | :--- |
| **Aantal lagen** | 2 | 2 |
| **Printdikte** | **1,60 mm** (standaard) | **0,80 mm** (bewust gekozen!) |
| **Koperdikte** | 1 oz (35 µm) | 1 oz (35 µm) |
| **Afwerking** | **ENIG** (aanbevolen boven HASL) | **ENIG** (sterk aanbevolen bij 5,8 GHz) |
| **Soldeermasker** | Groen/zwart; keepout zit al in `.gts` | Groen/zwart; keepout zit al in `.gts` |
| **Impedantiecontrole** | Niet strikt vereist (sporen ruim boven tolerantie), $\varepsilon_r \approx 4{,}4$ | Geef standaard FR-4 $\varepsilon_r \approx 4{,}35$ op; bij productie in serie bij voorkeur RO4350B (0,508 mm) |

### Waarom een soldeermasker-keepout (`F.Mask`) boven de antenne?
Standaard LPI-soldeermasker heeft een dikte van $20\text{–}35\,\mu\text{m}$ met $\varepsilon_r \approx 3{,}5\text{–}4{,}0$ en een hoge verliesfactor ($\tan\delta \approx 0{,}025$). Op 5,8 GHz verschuift een gesloten soldeermaskerlaag over een microstrip-patch de resonantiefrequentie al snel **100 tot 140 MHz omlaag** en verlaagt het rendement met 0,4–0,8 dB. Door een keepout-venster in `F.Mask` te plaatsen en de print in **ENIG (Electroless Nickel Immersion Gold)** te bestellen blijft het koper oxidatievrij én klopt de gesimuleerde frequentie aanzienlijk beter.

### Waarom een anti-pad (GND-uitsparing) onder de SMA-centerpin?
De soldeerpad van een SMA edge-launch connector is breder dan een dunne $50\,\Omega$-lijn en introduceert typisch $0{,}25\text{–}0{,}45\text{ pF}$ parasitaire shuntcapaciteit naar het onderliggende massavlak. Bij 5,8 GHz komt $0{,}35\text{ pF}$ overeen met een reactantie van $-j78\,\Omega$ parallel aan $50\,\Omega$ — genoeg om $|S_{11}|$ met meer dan 8 dB te verslechteren! Beide KiCad- en Gerber-ontwerpen bevatten daarom een berekende **B.Cu anti-pad** direct onder de SMA-signaalpad én meerdere directe GND-stitching via's in de SMA-massapoten.

---

## 2. Correct meten met een VNA

### Stap 1: SOL-kalibratie aan het referentievlak
1. Kalibreer de VNA (**Short – Open – Load**) aan het uiteinde van de meet-coaxkabel met een degelijke SMA-kalibratieset (over 1,5–3,5 GHz voor de IFA; 4,5–7,0 GHz voor de 5,8 GHz array).
2. Gebruik **Port Extension** (of automatische *Electrical Delay* met een kortgesloten dummy-connector) om de elektrische lengte van de SMA edge-launch connector ($\approx 8\text{–}10\text{ mm}$ in PTFE, ca. $40\text{–}48\text{ ps}$) weg te draaien. Zonder port extension klopt $|S_{11}|$ in dB nog redelijk, maar draait de fase op de Smith-kaart te veel rond.

### Stap 2: Voorkom mantelstromen (*common-mode cable effects*) — cruciaal bij de 2,45 GHz IFA!
Een 5,8 GHz microstrip-patch heeft een volledig, groot massavlak aan de achterzijde en is daardoor weinig gevoelig voor de coaxkabel. Een **2,45 GHz IFA** is daarentegen een asymmetrische straler waarbij stromen langs de rand van het $50\times 21\text{ mm}$ massavlak lopen:
- Schuif **2 à 3 RF-ferrietkernen** (type 43 of 61 materiaal voor GHz-onderdrukking) direct achter de SMA-connector op de meetkabel, óf plaats een $\lambda/4$-choke.
- Houd de print minstens **20 cm vrij** van houten/metalen werkbanken, handen en meetapparatuur (gebruik bij voorkeur een blokje geëxpandeerd polystyreen / piepschuim, $\varepsilon_r \approx 1{,}03$).

### Stap 3: Vergelijk direct met de Touchstone-bestanden
De gesimuleerde S-parameters staan klaar als standaard IEEE/EIA Touchstone-bestanden:
- `data/ifa_2g45_fr4.s1p`
- `data/patch_array_5g8_fr4.s1p`
- `data/patch_array_5g8_ro4350b.s1p`

Laad het `.s1p`-bestand direct als referentietrace in **NanoVNA-Saver**, **LibreVNA-GUI**, **QucsStudio**, **SimSmith** of `scikit-rf` om de gemeten VNA-curve één-op-één over de 3D FDTD-voorspelling heen te leggen.

---

## 3. Praktisch afregelen op de Smith-kaart (0402 $\pi$-netwerk op de IFA)

Mocht een goedkope FR-4 batch een afwijkende $\varepsilon_r$ hebben (bijv. 4,7 i.p.v. 4,4) of wordt de print in een kunststof behuizing geplaatst (wat de resonantie typisch 40–80 MHz omlaag trekt):

1. **Standaard bestukking:** plaats op `L1` een **0 Ω 0402 RF-jumper** en laat `C1` en `C2` leeg (DNP). Meet $S_{11}$ op de VNA.
2. **Alleen frequentieverschuiving omlaag door behuizing:** indien de resonantie > 60 MHz te laag ligt, kort de open tip van de IFA-arm met een scherp scalpel in stappen van **0,5 mm** in (ca. $+45\text{ MHz/mm}$ bij 2,45 GHz).
3. **Impedantie-aanpassing via het 0402 $\pi$-netwerk (`C1` – `L1` – `C2`):**
   - Meet $Z_{\text{in}}(2{,}445\text{ GHz})$ op het vlak van `L1` (via port extension).
   - Gebruik SimSmith of de Smith-kaart om een 2-element L-sectie (bijv. serie-spoel `L1` in de orde van $1{,}0\text{–}2{,}7\text{ nH}$ Murata LQW15AN + shunt-condensator `C1` of `C2` in de orde van $0{,}5\text{–}1{,}5\text{ pF}$ Murata GJM155 C0G/NP0, hoge $Q$) te kiezen die het meetpunt exact naar $50 + j0\,\Omega$ verplaatst.
   - Gebruik op 2,45 GHz uitsluitend **high-Q RF-componenten** (C0G/NP0 en draadgewonden of dunne-film spoelen met SRF > 6 GHz) om extra aanpassingsverliezen onder 0,2 dB te houden.

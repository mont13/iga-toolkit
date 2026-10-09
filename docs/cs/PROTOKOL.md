# Protokol měření: malá reálná sada pro bod v obraze (IGA26-PEF-DP-009)

Verze 1, 9. 10. 2026, napsaný před sběrem dat. Vychází z plánu, oddíl 4. Změna po otevření testu S3 se nepřipouští; každou odchylku zapsat sem s datem a důvodem.

**Otázka.** Kolik reálných snímků z pracoviště stačí, aby se model zlepšil ve třech číslech: platnost výstupu (%), doba odezvy (s), chyba polohy (mm).

**Data.** Robot (UR5e, Robotiq 2F-140) sám rozmístí tři předměty, kamera OAK-D SR PoE na stativu. Rozmístění:

| Relace | Rozmístění | Z toho nepřítomný předmět | Účel |
|---|---:|---:|---|
| S1 | 50 | 10 | učení (podmnožiny 10, 20, 40 rozmístění) |
| S2 | 10 | 2 | výběr epoch, rychlosti učení a prahu detektoru |
| S3 | 40 | 10 | test, jiný den nebo jiné světlo, kamera znovu postavená a znovu kalibrovaná |

*Změna 9. 10. 2026 (před sběrem dat):* S2 má 2 rozmístění s nepřítomným předmětem místo 0. Bez nich se práh detektoru bez učení na S2 vybrat nedá: přesnost přítomnosti je na S2 pro každý práh stejná, vyjde vždy nejnižší práh a detektor na S3 přijme každý nepřítomný předmět. Zjištěno při zkušebním běhu celé cesty na syntetických datech.

Místa jsou náhodná, nejméně 100 mm od sebe a 60 mm od okraje pracovního prostoru. Odstup platí i v každém mezikroku přesunů, tedy vůči předmětům, které se ještě nepřesunuly. U krabiček je natočení náhodné. Asi třetina rozmístění (bez nepřítomných) je se záměrným zákrytem: jeden předmět zakrývá 15–60 % plochy druhého (odhad ze siluet). Když to geometrie kamery nedovolí, rozmístění se zapíše jako běžné s poznámkou. Rozvrh podmínek se vylosuje před sběrem (`plan.json`, seed v konfiguraci). Přenos probíhá rychlostí do 0,25 m/s, i u kloubových pohybů. Spodek neseného předmětu je nejméně 100 mm nad nejvyšším stojícím předmětem. Každých 10 rozmístění a po každém zotavení se předměty vycentrují dvěma úchopy otočenými o 90°. Když centrování na místě blokují sousedé, odloží se na další rozmístění a zapíše do `meta.json`.

**Popisky a reference (bez ruční anotace).**
- Střed předmětu: xy z polohy TCP robota při uvolnění; z = rovina stolu (z dotyků hrotem) + polovina výšky z konfigurace.
- `point_px` je průmět středu přes kalibraci dané relace (konvence OpenCV, středy pixelů v celých číslech).
- Reference pro test je přímo poloha z robota.

**Výstup modelu (pevný).** `{"object_id": …, "present": true, "point_px": [u, v]}` nebo `{"object_id": …, "present": false}`. Metry se počítají paprskem z kamery do roviny ve výšce středu předmětu; výška se bere z konfigurace, ne z testu.

**Metriky.** Jmenovatelem jsou vždy všechny dotazy. Chybějící nebo neplatná odpověď je neúspěch.
- Primární: úspěch do 10 mm, tedy vodorovná chyba ≤ 10 mm u správného předmětu s `present: true`, dělená počtem přítomných dotazů. Práh je daný předem.
- Tři čísla:
  - platnost výstupu: striktní JSON podle schématu; vedle se uvádí i čtení po odstranění značek bloku kódu;
  - doba odezvy: samostatný proces, zahřátí, 100 dotazů, medián a 95. percentil;
  - chyba polohy: medián a 90. percentil.
- Vedlejší: úspěch do 5 a 20 mm, správný předmět, přítomnost (falešné přijetí a falešné odmítnutí).
- Intervaly: 95% bootstrap po rozmístěních, B = 2000, seed 0 (`eval/evaluate.py`).

**Porovnávané metody** (vše na S3, na stejných snímcích):
1. detektor bez učení (OWLv2, střed rámečku → metry; práh vybraný na S2);
2. základní Qwen2.5-VL-3B s výstupem bod v obraze;
3. základní Qwen s původním zadáním v metrech, ve striktním i shovívavém čtení;
4. LoRA doladěná na 10, 20 a 40 rozmístěních S1, vždy se třemi seedy.

**Co se na S3 nesmí ladit:** prahy, epochy, rychlost učení, prompt, výšky předmětů, kalibrace a výběr rozmístění. S3 se otevře jednou, až je vše vybrané na S2. Neúspěchy a nulové výsledky zůstávají ve výsledcích.

**Kontroly během sběru.**
- Kalibrace musí mít zbytkovou chybu na 8 bodech RMS ≤ 1,5 px a obě kontrolní místa ≤ 2 mm, jinak se opakuje.
- Neostrý nebo přepálený snímek ani snímek s posunutým pozadím se neuloží.
- Po každém rozmístění se kontroluje barevná skvrna v promítnuté siluetě. Při neshodě se rozmístění zahodí: zůstane na disku se stavem `discarded` a na konec rozvrhu se přidá náhrada se stejnou podmínkou.

**Přiblížení (A7).**
- Kohorta se zmrazí předem (`robot/approach.py plan`): jeden náhodný přítomný předmět na rozmístění S3, 20–30 případů.
- Cíl leží 10 cm nad horní plochou předmětu. Rychlost je do 0,1 m/s a každý pohyb potvrzuje obsluha.
- Neplatná nebo odmítnutá odpověď se nevykoná a zůstává ve jmenovateli.
- Vyhodnocení skriptem `eval/evaluate_iga_inspection_trials.py` s tolerancí 10 mm a tolerancí sledování 2 mm.

**Omezení.** Reference pochází z enkodérů robota, ne z nezávislého měření. Výšky jsou z konfigurace (ToF je volitelný). Kontrolní brána kalibrace 2 mm při přesnosti kliknutí 0,5 px zamítne zhruba 5 % jinak dobrých kalibrací (`README.md`, oddíl Verification), proto se kliká se zvětšením.

# Návod pro den v laboratoři: samočinný sběr dat robotem a přiblížení

Pro člověka u robota a u počítače (kroky 0–6). V příkazech je `$TK` adresář nástrojů na laboratorním počítači, například `export TK=/cesta/k/iga-toolkit`. Konfigurace je `$TK/config/lab.yaml`, vzniká kopií šablony `$TK/config/lab_ur5e.example.yaml`. Co se v ní vyplňuje, popisuje `$TK/README.md` (anglicky).

## Bezpečnost (platí po celý den)

1. U robota stojí po celou dobu běhu člověk **s rukou u nouzového tlačítka**. Na stůl se sahá, jen když robot stojí v domácí poloze a program čeká na klávesu.
2. Robot jede ve sníženém režimu z instalace: rychlost nástroje do 0,25 m/s, omezení prostoru, síla. Program navíc sám drží limity: sběr do 0,25 m/s, kalibrace a přiblížení do 0,1 m/s, nikdy mimo `safety.motion_box_m` a nikdy níž než 15 mm nad stolem.
3. Klávesy `q`, `Esc` nebo mezerník zastaví program robota. **Nenahrazují nouzové tlačítko.**
4. Kamera a stativ stojí mimo dosah ramene. Na robota nesmí v tu chvíli posílat příkazy nic jiného (jiný řídicí software ani pendant).
   - Programy běží v režimu **Remote Control**.
   - Pojíždění pendantem a změna aktivního TCP vyžadují režim **Local**. Po nastavení přepni zpět na Remote; `check_robot.py status` ukáže, ve kterém režimu robot je.
   - Spouštěj v terminálu, ne z IDE, aby stop klávesy fungovaly okamžitě.
5. První běh každého dne: jeden předmět, poloviční rychlost, sleduj celý cyklus. Program sám jede první 2 rozmístění poloviční rychlostí a každý přesun nechá potvrdit Enterem.
6. Každá chyba čtení z robota znamená zastavení. Nic se neobchází, ani bezpečnostní kontrola v programu.

## Co s sebou

- notebook nebo PC s nainstalovaným `iga-toolkit` (README, testy prošly), napájení, síťový kabel;
- OAK-D SR PoE + PoE injektor/switch + kabel, stativ (nebo jiná kamera s pevným ostřením + šachovnice 9×6, čtverec 25 mm, na tvrdé desce);
- hrot: tužka nebo kolík, který chapadlo pevně drží;
- tři předměty (matné, barevné, odlišné od stolu i od sebe, do 80 mm šířky, stojí samy, žádná koule);
- posuvné měřítko nebo pravítko, lepicí páska na značku vložení a na odkládací místo;
- dvě světla s rozptylem (pro S3 jiné světlo), externí disk na kopii dat;
- tento návod, `$TK/docs/cs/PROTOKOL.md`, papír na ruční zápis (tabulka na konci).

## Krok 0: nastavení (30 min)

1. Postav kameru šikmo shora, 0,5–0,7 m od středu pracovního prostoru. Čím nižší úhel (kolem 30°), tím snáz vznikne zákryt. Od teď se kamerou nehýbe.
2. Zkontroluj kameru: `cd $TK && python capture/capture.py --config config/lab.yaml --selftest --out data/camera_selftest`. Výpis musí ukázat RGB snímek, hloubku a vnitřní parametry. Nastav světla, pak zapiš expozici a vyvážení bílé do `camera` (nebo je nech zamknout automaticky).
3. Robot: zapnout, uvolnit brzdy, Remote Control. Pak spusť `cd $TK && python robot/check_robot.py status --config config/lab.yaml`. Na konci musí být „PROBLÉMY: žádné“. Sériové číslo a verzi zapiš do tabulky.
4. Dvě kloubové polohy (v režimu Local najeď na pendantu, pak `python robot/check_robot.py pose --config config/lab.yaml`):
   - **HOME** mimo záběr: vlož řádek `home_q_rad`;
   - **READY** nad středem pracovního prostoru, nástroj svisle dolů, asi 15–20 cm nad nejvyšším předmětem: vlož řádek `ready_q_rad`.

   Kloubové pohyby vedou jen mezi HOME a READY. Program podle modelu `kinematics: UR5e` sníží rychlost tak, aby nástroj nepřekročil 0,25 m/s, a zkontroluje, že dráha nejde nízko nad stolem, nad předměty ani u kamery.
5. Pracovní prostor (`workspace`), odkládací místo (`parking`, **mimo záběr**), značka vložení (`centering.insert_xy_m`) a kvádr `safety.motion_box_m`: polohy odečti stejně, najetím a příkazem `pose`. Na stůl nalep značky.
6. Předměty: výšku a rozměry změř posuvkou, vyplň `objects` (anglický `name`, třeba `red box`).
7. Chapadlo z počítače: `python robot/check_robot.py gripper --config config/lab.yaml` (zavře a otevře, každé s potvrzením). Neaktivované chapadlo program sám neaktivuje, protože aktivace hýbe prsty. Ve sběru se aktivace provede jednou na začátku po potvrzení „ruce pryč“. Ověř, ve kterém směru se prsty zavírají při natočení 0 (`gripper.closing_axis_deg`), a změř šířku otevření, tloušťku, šířku a délku prstu.
8. Zkušební pohyb 2 cm nahoru a zpět: `python robot/check_robot.py move-test --config config/lab.yaml`.
9. Kontrola plánu bez robota: `python collect/scene_maker.py --config config/lab.yaml --session S1 --plan-only`. Ukáže, zda jdou rozmístění naplánovat (prsty, odkládací místo mimo záběr) a kolik zákrytů je proveditelných.

**Když chapadlo z počítače nejde** (bod 7 selže, ale `status` a `move-test` prošly), sbírají se S1, S2 a S3 v záložním režimu 4.8. Předměty pokládá obsluha na obrysy, které ukáže program, a robot je změří hrotem, který zůstává v chapadle. Kalibrace (krok 1, pro S3 znovu) je stejná. Krok 2 odpadá a sběr v krocích 3 a 4 běží podle [ZALOZNI_REZIM_4_8.md](ZALOZNI_REZIM_4_8.md) (`collect/manual_measure.py`). Přiblížení (krok 5) v tomto režimu nejde.

## Krok 1: kalibrace kamery k robotu (15 min)

1. Upni hrot do chapadla, doprostřed prstů. Na pendantu změř jeho TCP 4bodovou metodou a nastav ho jako **aktivní** TCP. Hodnotu zapiš do `tcp.pointer_expected_m` v metrech; pole je povinné. Program kontroluje, že aktivní TCP sedí na 1 mm a nemá rotaci. Krok `run` navíc odmítne jiný TCP, než jaký byl aktivní při měření stolu, jinak by hrot narazil do stolu.
2. Rovina stolu: `python calib/pointer_calibration.py table --config config/lab.yaml --out data/table_plane.json`. Pendantem přiveď hrot lehce na stůl, nejlépe ve 4 rozích pracovního prostoru, a pokaždé stiskni Enter. Program se sám nehýbe. Po posledním bodu stiskni `f`. Odchylky bodů mají být pod 1 mm.
3. Kalibrace: `python calib/pointer_calibration.py run --config config/lab.yaml --table data/table_plane.json`.
   - Robot objede 8 bodů: 4 těsně nad stolem (2 cm), 4 ve výšce 10 cm. Před každým pohybem čeká na Enter.
   - U každého bodu klikni ve fotce na špičku hrotu. Otevře se zvětšení, v něm klikni přesně a stiskni Enter. Klávesa `r` znamená znovu, `s` přeskočit bod.
   - Pak následují 2 kontrolní body.
   - Musí vyjít **RMS ≤ 1,5 px a kontrolní body ≤ 2 mm**, jinak stav FAIL a opakovat.
4. Cestu k `calibration.json` vypsanou na konci zapiš do `calibration_file`.

Při FAIL zkontroluj aktivní TCP hrotu a jeho pevnost v chapadle a klikej přesněji se zvětšením. Při přesnosti kliknutí kolem 0,5 px brána 2 mm občas zamítne i dobrou kalibraci; těsný neúspěch (2,0–2,5 mm) zopakuj.

## Krok 2: vložení předmětů (5 min)

1. Hrot vyndej a na pendantu přepni aktivní TCP na chapadlo. Musí sedět s `tcp.gripper_expected_m` na 1 mm.
   - Pozor: v instalaci robota může být uloženo víc TCP chapadla (lišících se o milimetry). Polohy předmětů v datech jsou xy aktivního TCP, takže musí ležet přesně uprostřed mezi prsty.
   - Když se TCP chapadla a TCP hrotu liší v xy o víc než 2 mm, program upozorní a chce potvrzení.
2. Spusť sběr, viz krok 3. První rozmístění začíná vložením. Pro každý předmět robot najede nad značku a otevře chapadlo. Postav předmět na stůl pod chapadlo na značku, krabičku prvním rozměrem z `size_m` (delší stranou) podél osy x robota, odstup a stiskni Enter. Robot předmět chytí, pustí, otočí se o 90°, chytí znovu (tím ho vycentruje) a odnese.

## Krok 3: samočinný sběr S1 a S2 (asi 70 min)

`cd $TK && python collect/scene_maker.py --config config/lab.yaml --session S1`, potom totéž s `--session S2`.

- Každé rozmístění: plán → kontrola dosažitelnosti všech poloh → přesuny → domů → snímek → kontrola barevných skvrn → uložení do `data/S1_<čas>/layouts/Lxxxx/`.
- Po prvním rozmístění program ukáže `overlay.png`. Zkontroluj, že zelené obrysy sedí na předmětech, a potvrď Enterem. Tím se naučí barvy předmětů.
- Nepřítomný předmět odveze robot na odkládací místo, zákryt si naplánuje sám. Každých 10 rozmístění předměty znovu vycentruje.
- Obsluha jen hlídá tlačítko a reaguje na zastavení.

### Když se program zastaví

| Hlášení | Co udělat |
|---|---|
| „u očekávané polohy je jen X % pixelů barvy předmětu“ (předmět spadl nebo se posunul) | Program se ptá „Co dál?“. `r` znamená sundat všechny předměty ze stolu a znovu je vložit (spolehlivé). `c` znamená, že předměty jsou ručně postavené přesně na obrysy v `recovery_overlay.png` (čerstvá fotka s obrysy, kde je program čeká) a program je vycentruje. `a` ukončí sběr. Rozmístění zůstane jako `discarded` a na konec se doplní náhradní. |
| „nelze naplánovat“ | Chyba geometrie nebo konfigurace (prsty, odkládací místo, IK). Sběr skončí bez zahození rozmístění. Uprav konfiguraci a navaž `--resume`. |
| „chapadlo nezachytilo předmět“ | Zkontroluj, kde předmět je, pak `r`. |
| „V chapadle je asi předmět…“ | Chyť předmět rukou, stiskni `o` (chapadlo se otevře), pak `r`. Volba `a` ukončí sběr; navázání pak odmítne pokračovat, dokud předmět z chapadla nevyndáš (pendant) a v `state.json` nenastavíš `"held": null`. |
| Po každé chybě | Robot se po potvrzení „ruce pryč“ nejdřív svisle zvedne a teprve pak jede domů. Následující rozmístění jede znovu opatrně: poloviční rychlostí a s potvrzením každého přesunu. |
| „Pozadí snímku se změnilo“ | Když v záběru něco překáželo (ruka, předmět), odstraň to a stiskni `o`. Když se kamera pohnula, stiskni `k`: sběr končí, je nutná nová kalibrace (krok 1) a nová relace. |
| „robot zastaven (PROTECTIVE_STOP…)“ / nouzové tlačítko | Na pendantu zjisti příčinu, uvolni stop, ověř volný prostor. Pak pokračuj volbou `r`, případně program spusť znovu s `--resume data/S1_<čas>`. |
| „Robot není připraven“ | Na pendantu: zapnout, brzdy, Remote Control, zastavit jiný program. |
| Neostrý nebo přepálený snímek | Zkontroluj světlo a ostrost. Program to třikrát zkusí, pak rozmístění zahodí. |

Přerušený sběr se navazuje příkazem `python collect/scene_maker.py --config config/lab.yaml --resume data/S1_<čas>`. Stav předmětů je v `state.json`. Navázání vždy použije kalibraci a referenční snímek relace. Pokud `calibration_file` v konfiguraci ukazuje na jinou kalibraci (kamera se pohnula), navázání odmítne a je třeba nová relace. Pokud jsi předměty mezitím ručně přesunul, zvol při první otázce `r`.

Popisky pro učení vzniknou na konci relace: `python collect/make_labels.py --session-dir data/S1_<čas>`.

## Krok 4: test S3 (druhý den nebo po změně světla, asi 60 min)

1. Změň světlo, kameru sundej a znovu postav.
2. Proveď znovu krok 1 (nová kalibrace a nový `calibration_file`) a krok 2.
3. Spusť `python collect/scene_maker.py --config config/lab.yaml --session S3` a potom `make_labels.py` stejně jako u S1.
4. Snímky S3 se neprohlížejí kvůli ladění. Test se otevře jednou (`PROTOKOL.md`).

## Krok 5: přiblížení robotem (A7, asi 40 min)

Model odpoví na snímky S3 mimo laboratoř a vznikne soubor odpovědí `answers.jsonl` (řádky `sample_id`, `method`, `raw_text`, `latency_s`). V laboratoři robot rozmístění S3 znovu postaví a najede nad předmět podle odpovědi.

**Kontrola nástroje a TCP před přiblížením:**
- na chapadle není hrot, aktivní je TCP chapadla;
- `python robot/check_robot.py status` ukazuje TCP offset shodný s pendantem;
- payload v instalaci odpovídá chapadlu (hmotnost 2F-140 podle výrobce, potvrdit na pendantu);
- kamera ani stativ nejsou v dráze.

Postup:
1. Zmraz kohortu před prvním pohybem. Hodnoty z pendantu zapiš i do ruční tabulky.
   ```
   python robot/approach.py plan --dataset data/S3_<čas>/dataset.jsonl --out-dir data/approach_plan --method <model> --mode physical --robot-model UR5e --robot-serial <sériové číslo> --tool-id robotiq_2f140 --calibration-record-id <S3 calibration.json> --reference-measurement-record-id <S3 relace> --tcp-translation-m <x y z> --tcp-rotation-vector-rad <rx ry rz>
   ```
   Program vypíše rozmístění v pořadí.
2. Pro každé vypsané rozmístění L:
   - `python collect/scene_maker.py --config config/lab.yaml --resume data/S3_<čas> --restore-layout L` (robot předměty přestaví, každý přesun potvrdíš; vypíše odchylky od uložených poloh v mm);
   - `python robot/approach.py run --config config/lab.yaml --plan-dir data/approach_plan --predictions answers.jsonl --out-dir data/approach_run --layout L`.
   - U každého pokusu program ukáže, kam model ukázal a kam pojede. Enter = jet, `n` = odmítnout (zapíše se jako odmítnuto obsluhou).
   - Robot jede z domovské polohy nad stůl a pak lineárně do bodu 10 cm nad předmětem rychlostí do 0,1 m/s. Průběh se zaznamenává přes RTDE. Pak se robot vrací domů.
3. Neplatnou odpověď nebo `present: false` robot nevykoná; i to je výsledek.
4. Až jsou hotová všechna rozmístění, spusť vyhodnocení příkazem vypsaným na konci posledního běhu (`eval/evaluate_iga_inspection_trials.py`).

**Co zapsat ručně** (papír nebo `data/approach_run/rucni_zapis.txt`):
- datum, kdo obsluhoval, model robota, sériové číslo, verze PolyScope;
- TCP a payload z pendantu, nástroj, ID kalibrace S3;
- u každého pokusu: zda je nástroj vizuálně nad správným předmětem (ano / ne / nejisté) a případné zásahy (stop, odmítnutí a proč);
- osvětlení a jiné neobvyklé okolnosti.

## Krok 6: předání dat (10 min)

1. Celý adresář `data/` (relace, kalibrace, `table_plane.json`, `approach_run`) zkopíruj na externí disk ještě v laboratoři.
2. Kontrolní součty: `cd $TK/data && find . -type f -exec sha256sum {} + > SHA256SUMS.txt`, totéž na kopii a porovnat.
3. Nic nemazat. Zahozená rozmístění jsou součástí výsledků.

## Ruční zápis (tabulka)

| Položka | Hodnota |
|---|---|
| Datum, obsluha | |
| Robot, sériové číslo, PolyScope | |
| TCP hrotu (pendant) | |
| TCP chapadla, payload (pendant) | |
| Kalibrace S1/S2: soubor, RMS px, kontrolní mm | |
| Kalibrace S3: soubor, RMS px, kontrolní mm | |
| Osvětlení S1/S2 a S3 | |
| Předměty: název, rozměry, výška | |
| Zastavení a zásahy (čas, co, proč) | |

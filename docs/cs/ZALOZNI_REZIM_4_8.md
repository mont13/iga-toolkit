# Záložní režim 4.8: předměty pokládá obsluha, robot je změří hrotem

Verze 9. 10. 2026. Program `collect/manual_measure.py`, plán měření oddíl 4.8. V příkazech je `$TK` adresář nástrojů na laboratorním počítači (jako v `docs/cs/NAVOD_LABORATOR.md`).

## Kdy ho použít

- Když kontrola `python robot/check_robot.py gripper --config config/lab.yaml` ukáže, že chapadlo Robotiq **nejde ovládat z počítače** (jen z pendantu), ale `check_robot.py status` a `move-test` prošly. Pohyby robota a čtení RTDE z počítače tedy fungují.
- Když chapadlo z počítače jde, záložní režim nepoužívej. Hlavní režim (`collect/scene_maker.py`) je rychlejší a nepotřebuje obsluhu u každého rozmístění.
- Když z počítače nejde ani pohyb robota, tento režim nepomůže. Zbývá poslední záloha z plánu 4.8: tištěné listy s obrysy.

## Co je jinak než v hlavním režimu

| | Hlavní režim | Záložní režim 4.8 |
|---|---|---|
| Kdo pokládá předměty | robot chapadlem | obsluha rukou na zelené obrysy, které program ukáže ve fotce |
| Nástroj na robotu | chapadlo, aktivní TCP chapadla | hrot sevřený v chapadle, aktivní TCP hrotu (musí sedět s kalibrací na 1 mm) |
| Odkud je poloha předmětu | TCP chapadla při puštění předmětu | TCP hrotu při dotyku středu horní plochy, potvrzeném obsluhou |
| Střed předmětu | xy z TCP, z = rovina stolu + polovina výšky | xy z TCP hrotu při dotyku, z = rovina stolu + polovina výšky (výška z `config/lab.yaml`, posuvné měřítko). Výška dotyku slouží jen ke kontrole (±3 mm). |
| Rozvrh S1/S2/S3, nepřítomný předmět, zákryt, odstup ≥ 100 mm | podle `plan.json` | stejný rozvrh i stejná pravidla plánu. Nepřítomný předmět obsluha nepoloží do záběru a potvrdí to. |
| Snímek a kontroly | po návratu domů; ostrost, přepal, pohnuté pozadí, barevná skvrna | stejně |
| `dataset.jsonl` | `collect/make_labels.py` | stejný skript, stejný formát (ověřeno testem) |
| Čas na rozmístění | asi 1 minuta samočinně | odhad 1,5–2,5 minuty s obsluhou |
| Přiblížení robotem (krok 5) | ano | **ne**: obnova rozmístění (`scene_maker.py --restore-layout`) potřebuje chapadlo |

Co se zapisuje navíc: `session.json` má `"mode": "manual_4_8"`, `meta.json` každého rozmístění má `touches` (každý dotyk: poloha TCP, odchylka od plánu, odchylka výšky, kroky) a `placement`. Pole `release_tcp_pose` v datasetu obsahuje polohu TCP hrotu při dotyku. Snímek před dotyky je uložen jako `layouts/Lxxxx/placement_rgb.png`, aby šlo dodatečně ověřit, že dotyk předmětem nepohnul.

Proč se výška středu nebere z dotyku: kroky po 1 mm určí výšku dotyku jen s rozlišením 0–1 mm. Protokol přitom převádí bod v obraze na metry paprskem do roviny „stůl + polovina výšky“. Střed nad touto rovinou by u šikmé kamery posunul popisky vodorovně. V URSim to dalo i u přesné odpovědi medián chyby 1,9 mm místo desetin milimetru (`README.md`, oddíl Verification).

## Bezpečnost

Pravidla hlavního režimu platí beze změny:

- Na stůl se sahá, jen když robot stojí v domácí poloze (HOME, mimo záběr) a program čeká na klávesu. Předměty se pokládají právě v tomto stavu.
- Kloubové pohyby vedou jen do HOME a READY. Lineární pohyby jsou nejvýš 0,25 m/s (přenos 0,20 m/s), posledních 30 mm sjezdu k předmětu a kroky po 1 mm 0,05 m/s. První dvě rozmístění každého spuštění jedou poloviční rychlostí.
- Přenos mezi předměty vede ve výšce nejméně 100 mm nad nejvyšším předmětem. Hrot nikdy nevyjede z `safety.motion_box_m` a nikdy není níž než 15 mm nad stolem.
- Před každým pohybem je potvrzení: Enter před jízdou do READY, před najetím ke každému předmětu a před návratem domů. Každý krok 1 mm je samostatná klávesa.
- Každá chyba znamená stop. Rozmístění se zahodí (zůstane na disku jako `discarded`) a na konec rozvrhu se doplní náhradní se stejnou podmínkou.
- Klávesy `q`, `Esc` a mezerník zastaví program robota. **Nenahrazují nouzové tlačítko**, u kterého stojí člověk po celou dobu.

Navíc pro hrot:

- **Hrot netlačí.** Samočinný sjezd končí 3 mm nad očekávanou horní plochou, dál jede robot jen po krocích 1 mm. Program nepošle hrot níž než 3 mm pod očekávanou horní plochu. Do strany posune hrot jen ve výšce 3 mm nad plochou, jinak by mohl narazit do boku předmětu.
- Hrot se smí posunout nejvýš 15 mm od plánovaného místa v každé ose. Leží-li předmět dál, polož ho znovu (klávesa `p`).
- Freedrive se nepoužívá. Chapadlo program vůbec neovládá ani neaktivuje.

## Příprava (navíc proti hlavnímu režimu)

1. **Hrot.** Sevři ho v chapadle z pendantu (URCap Robotiq). Na pendantu změř jeho TCP 4bodovou metodou, nastav ho jako aktivní a zapiš do `tcp.pointer_expected_m`. Hrot zůstává v chapadle celý den, od kalibrace po poslední rozmístění. Když se uvolní nebo se vyndá, změř TCP znovu. Pokud se změnilo o víc než 1 mm, program odmítne pokračovat a je nutná nová kalibrace.
2. **Konfigurace** je stejná `config/lab.yaml` jako pro hlavní režim. Povinné jsou:
   - `tcp.pointer_expected_m`;
   - `parking.slots_xy_m`, tedy odkládací místo mimo záběr pro nepřítomný předmět;
   - u předmětů `name`, `shape`, `size_m` a `height_m`. Výšku měř posuvným měřítkem na 0,1 mm, protože přímo určuje střed i kontrolu dotyku.

   Pro záložní režim nejsou potřeba `grasp_height_m`, `centering.insert_xy_m`, `tcp.gripper_expected_m` ani rozměry prstů.
3. **Kalibrace** (krok 1 návodu) proběhne stejně. TCP hrotu se zapíše do `calibration.json` a záložní režim ho vyžaduje.
4. **Šipky os.** Na pendantu (Move, soustava Base) zjisti, kam míří osy +x a +y základny robota. Nalep šipky na stůl, ať je jasné, kterou klávesou hrot posunout.
5. **Monitor.** Otevři v prohlížeči obrázků, který se sám obnovuje (Linux: `eog`), soubor `data/<relace>/aktualni_obrysy.png`. Monitor postav tak, aby na něj obsluha viděla od stolu.

## Postup krok za krokem

Spuštění pro relaci S1:

```bash
cd $TK && python collect/manual_measure.py --config config/lab.yaml --session S1
```

S2 a S3 se spouští stejně s `--session S2` a `--session S3`. S3 se sbírá jiný den nebo při jiném světle, s kamerou znovu postavenou a s novou kalibrací. Na začátku program jednou potvrdí bezpečnost a pošle robota domů. Potom pro každé rozmístění:

1. Robot stojí doma. Program vypíše, kam patří který předmět: x a y v mm a u krabičky natočení. Uloží fotku se zelenými obrysy (`aktualni_obrysy.png` a `layouts/Lxxxx/placement_overlay.png`).
2. Polož předměty na obrysy, krabičku natoč podle obrysu. Předmět označený **NEPOKLÁDAT** dej na odkládací místo mimo záběr. Při záměrném zákrytu se drž obrysů přesně.
3. Stiskni `o` pro novou fotku s obrysy a zkontroluj, že předměty sedí v obrysech na pár milimetrů. Uprav je a fotku obnov znovu. Pak dej ruce pryč a stiskni Enter.
4. Je-li v rozmístění nepřítomný předmět, potvrď Enterem, že není v záběru.
5. Enter: robot jede do READY.
6. Pro každý předmět:
   - Enter: hrot najede nad plánované místo a sjede na 3 mm nad horní plochu.
   - Ve výšce 3 mm posuň hrot nad střed horní plochy. Dívej se ze dvou stran, kolmých na sebe.
   - Klávesou `d` sjížděj po 1 mm, dokud se hrot nedotkne nebo dokud mezera není menší než 1 mm. Hrot nesmí předmět tlačit ani posunout.
   - Stiskni `t`. Program přečte polohu TCP z robota a zapíše střed.

| Klávesa | Co udělá |
|---|---|
| `4` / `6` | hrot o 1 mm ve směru −x / +x (jen ve výšce 3 mm nad plochou) |
| `2` / `8` | hrot o 1 mm ve směru −y / +y (jen ve výšce 3 mm nad plochou) |
| `d` / `n` | hrot o 1 mm dolů / nahoru |
| `t` | hrot se dotýká středu horní plochy: zapsat |
| `p` | předmět leží daleko od obrysu: hrot odjede domů, předměty polož znovu (bod 1) |
| `z` | zahodit rozmístění (předmět se pohnul, spadl, cokoli podezřelého) |

   Když je dotyk víc než 3 mm od očekávané výšky (rovina stolu + výška z konfigurace), program ho nezapíše a řekne proč. Buď se hrot ještě nedotýká, nebo nesedí výška v konfiguraci, nebo předmět nestojí rovně.
7. Po posledním předmětu stiskni Enter. Hrot jede nahoru, do READY a domů (mimo záběr). Pak program vyfotí snímek se stejnými kontrolami jako hlavní režim. U prvního snímku relace se naučí barvy předmětů a vypíše cestu k `overlay.png`. Zkontroluj, že obrysy a křížky sedí na předmětech, a potvrď.
8. Další rozmístění začíná znovu bodem 1.

### Když se program zastaví

Robot se po potvrzení „ruce pryč“ svisle zvedne a jede domů. Volba `r` pokračuje dalším rozmístěním, předměty se položí znovu podle nových obrysů. Volba `a` sběr ukončí. Hlášení o pohnutém pozadí, neostrém snímku nebo stopu robota se řeší stejně jako v hlavním režimu (tabulka „Když se program zastaví“ v `docs/cs/NAVOD_LABORATOR.md`).

### Navázání a popisky

Přerušený sběr se navazuje příkazem:

```bash
cd $TK && python collect/manual_measure.py --config config/lab.yaml --resume data/S1_<čas>
```

Relaci záložního režimu navazuj jen tímto programem. Popisky vzniknou stejně jako v hlavním režimu:

```bash
cd $TK && python collect/make_labels.py --session-dir data/S1_<čas>
```

## Co zapsat ručně

Navíc k tabulce „Ruční zápis“ v `docs/cs/NAVOD_LABORATOR.md`:

| Položka | Hodnota |
|---|---|
| Proč běžel záložní režim 4.8 (výpis `check_robot.py gripper`) | |
| TCP hrotu z pendantu; kolik mm hrot vyčnívá z prstů; zda se během dne uvolnil nebo vyndal | |
| Výšky předmětů posuvným měřítkem (tři měření na předmět) | |
| Kdo pokládal předměty a kdo hlídal nouzové tlačítko; střídání | |
| Rozmístění zahozená klávesou `z` a proč (předmět se při dotyku pohnul, převrhl…) | |
| Čas začátku a konce každé relace (pro odhad času na rozmístění) | |

Použití záložního režimu je odchylka od protokolu: reference je dotyk hrotem, který vystředí obsluha, ne poloha puštění. Zapiš ji do `docs/cs/PROTOKOL.md` s datem a důvodem (dělá vedoucí měření, ne program).

## Čas na rozmístění

Odhad pro člověka:

| Část | Čas |
|---|---|
| položení tří předmětů na obrysy a kontrola fotkou | 30–60 s |
| měření tří předmětů: najetí asi 10 s, plus asi 8 kroků po 1 mm na předmět | 45–90 s |
| návrat domů a snímek | asi 10 s |
| **celkem na rozmístění** | **1,5–2,5 min** |

Pro celé relace to dává S1 + S2 (60 rozmístění) 1,5–2,5 h a S3 (40 rozmístění) 1–1,7 h. Ke každé relaci se přičte 15 minut kalibrace a přestávky; obsluhu je dobré střídat asi po 20 rozmístěních.

V URSim trvalo jedno rozmístění bez čekání na člověka 16–30 s. Simulovaná obsluha pokládala s chybou σ = 3 mm a potřebovala medián 7 kroků po 1 mm na předmět (`README.md`, oddíl Verification). Skutečný čas člověka se v simulaci změřit nedá.

## Rizika

| Riziko | Dopad | Co s tím |
|---|---|---|
| Obsluha nevystředí hrot přesně | chyba středu v xy asi 1–2 mm, u větších horních ploch víc; v hlavním režimu je střed z chapadla s přesností kolem 1 mm | Dívat se ze dvou stran, použít tenký hrot. Uvést v omezeních článku. |
| Hrot předmět při dotyku posune nebo převrhne | poloha v datech neodpovídá snímku | Kroky po 1 mm a zastavit při mezeře pod 1 mm. Když se předmět pohne, zahodit (`z`). Kontrola skvrny chytí jen hrubý posun. Snímek před dotyky (`placement_rgb.png`) umožní kontrolu dodatečně. |
| Výška v konfiguraci nesedí | střed posunutý ve z o polovinu chyby; dotyky se odmítají | Měřit posuvným měřítkem. Dotyk mimo ±3 mm program nezapíše. |
| Hrot se v chapadle posune | všechna data stejně posunutá | Hrot nevyndávat. Při podezření znovu změřit TCP; při změně nad 1 mm nová kalibrace a nová relace. |
| Natočení krabičky se neměří, bere se z plánu | odhad zákrytu a maska kontroly skvrny jsou mírně nepřesné | Krabičku pokládat podle obrysu. Na popisky (bod v obraze, střed) to vliv nemá. |
| Obsluha zavadí o kameru nebo stativ (stojí u stolu často) | posun pozadí, sběr končí | Stativ mimo cestu k předmětům. Nová kalibrace a nová relace. |
| Ruka nebo tělo v záběru při snímku | dotaz „Co se stalo?“ (`o`/`k`) | Po posledním Enteru odstoupit od stolu. |
| Únava a chyby z rutiny (100 rozmístění, asi 30 kláves na každé) | chybné dotyky, zahozená rozmístění | Střídat se, dělat přestávky (`--resume` je bezpečné). |
| Přiblížení robotem (krok 5) v tomto režimu nejde | chybí měření celého řetězce na fyzickém robotu | Samostatný úkol. Do té doby zůstává URSim. |

## Jak je to ověřené

- Offline test `tests/test_manual_measure.py`: falešný robot, syntetická kamera a simulovaná obsluha, která pokládá s chybou σ = 3 mm. Tři rozmístění, jedno s nepřítomným předmětem. Středy sedí s pravdou do 2 mm. `dataset.jsonl` má stejné klíče i typy jako hlavní režim a projde stejným `eval/evaluate.py`. Test dál kontroluje pravidla pohybu, odmítnutí předčasného dotyku, zahození rozmístění s posunutým předmětem, TCP hrotu proti kalibraci a meze kroků.
- Běh v URSim: `tests/ursim/run_ursim_manual.py`, výsledky v `README.md` (oddíl Verification).
- Na fyzickém robotu režim neběžel.

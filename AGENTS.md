# Review změn

Před commitem nebo předáním každé ucelené změny pověř jednoho nezávislého agenta `module_reviewer`. Předej mu zadání, základ pro porovnání a rozsah změny včetně nových souborů, testů, skriptů, konfigurace a dokumentace, kterých se týká. Profil agenta určuje, kdy k základnímu review připojit architektonickou kontrolu.

Počkej na jeho společný report. Doložené problémy v rozsahu zadání oprav a opravená místa vrať témuž reviewerovi, pokud je stále dostupný. Při předání stručně uveď výsledek a případné podstatné neověřené chování.

Pokud klient nenabízí pojmenovanou roli, předej jednomu běžnému subagentovi instrukce z `~/.codex/agents/module_reviewer.toml`. Pokud delegace není dostupná, postupuj podle téhož profilu a označ výsledek jako vlastní kontrolu.

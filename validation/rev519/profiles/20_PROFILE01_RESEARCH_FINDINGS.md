# Итоги PROFILE-01

Точный профиль B наследует пакет Noocracy-opt. В десяти архивных версиях совпадают 14 присваиваний, включая налоги на капитал и труд 79,5847% и 5,6322%. Код прямо описывает пакет как результат GA-поиска по благосостоянию. Архивная процедура максимизирует средний накопленный индекс населения с мягкими штрафами. Формула интегрируемого потока и её веса совпадают с V9. Точное исполнение, давшее B, не восстановлено. Файл policy_opt_summary.xlsx содержит другой результат, совпадающий с комментированным альтернативным набором фабрики по всем 14 полям. Найденный поздний candidate=0 воспроизводит исходный B как контроль.

A происходит из make_cyberpunk. В архиве подтверждены её литералы, а не способ их выбора. Точное совпадение 148 полей REV5.17 S13 с замороженным CSV проверено. Из них 17 различаются. Исходники обеих фабрик доступны в снимке d0d223b от 26 августа 2026, что не датирует исходные прогоны.

| Серия | Пар | Более высокий индекс B и меньшее инвестиционное приращение B |
|---|---:|---:|
| P0 | 4 420 | 3 724 |
| P1 | 4 420 | 4 172 |
| P2 | 4 420 | 4 110 |
| B1 | 1 768 | 1 416 |
| V9.1 | 4 420 | 3 806 |
| Всего | 19 448 | 17 228 |

Во всех 19 448 парах уровни индексов выше у населения B и у владельцев A. Сочетание более высокого индекса населения с меньшим интегральным выпуском воспроизводится в 13 147 из 13 260 пар P0/P1/P2. Оно не является явной целью восстановленного GA. Эффекты к собственному контролю, переходные эпизоды и структурная чувствительность представляют последующее описание фиксированных профилей. Для конечной демографии возможен отбор через штраф за низкое P, но неизвестно, применялся ли он при получении B. Декомпозиция DEM-01 остаётся адресной. Статья может раскрыть происхождение B и сохранить анализ свойств профилей на полной сетке без претензии на независимую проверку отбора.

| Статус | Решение и основание |
|---|---|
| PROFILE01_STATUS | AUDIT_COMPLETE_WITH_ORIGIN_RUN_NOT_RECOVERED |
| PROFILE_A_PROVENANCE_STATUS | FACTORY_VERIFIED_SELECTION_UNKNOWN, make_cyberpunk в python55.py |
| PROFILE_B_PROVENANCE_STATUS | WELFARE_GA_LINEAGE_DOCUMENTED, make_noocracy_opt в python55.py и архивных GA-версиях |
| OPTIMIZATION_HISTORY_RECOVERED | PARTIAL, реализация и другой итоговый кандидат доступны. Журнал B отсутствует |
| OPTIMIZATION_OBJECTIVE_VERIFIED | LEGACY_CODE_VERIFIED_EXACT_RUN_UNKNOWN, evaluate_policy_robust и PolicyOptimizationProblem |
| POPULATION_INDEX_SELECTION_TARGET | WELFARE_ORIENTATION_DOCUMENTED, формула архивного GA проверена. Полная цель запуска B неизвестна |
| OWNERS_INDEX_SELECTION_TARGET | UNKNOWN_FOR_A_AND_B. В single-objective GA отсутствует, в отдельном MOO присутствует |
| DEMOGRAPHY_SELECTION_TARGET | POSSIBLE_VIABILITY_FLOOR. P100 настраивается как мягкий порог, применение к B не подтверждено |
| PHYSICAL_OUTPUT_SELECTION_TARGET | ABSENT_IN_RECOVERED_GA, точная история B неизвестна |
| PARAMETER_SEARCH_SPACE_RECOVERED | ARCHIVED_IMPLEMENTATION_VERIFIED. 14 входных координат, два симплекса |
| PARAMETER_FREEZE_POINT_VERIFIED | RELEASE_IDENTITY_VERIFIED_DATE_UNKNOWN. S13 и исходные CSV совпадают |
| SELECTION_EVALUATION_OVERLAP_STATUS | OVERLAP_UNKNOWN для точного отбора. Индекс и горизонт 100 лет совпадают с архивным GA |
| P0_SELECTION_OVERLAP | OVERLAP_UNKNOWN. Архивная GA-процедура использует другое правило истощения, сетку сценариев и шаг |
| P1_SELECTION_OVERLAP | OVERLAP_UNKNOWN. В восстановленном GA нет P1 |
| P2_SELECTION_OVERLAP | OVERLAP_UNKNOWN. В восстановленном GA нет P2 |
| B1_SELECTION_OVERLAP | OVERLAP_UNKNOWN. В восстановленном GA нет B1 |
| V91_SELECTION_OVERLAP | OVERLAP_UNKNOWN. В восстановленном GA нет DISPLACEMENT |
| POST_SELECTION_FINDINGS_IDENTIFIED | YES, приращения, выпуск, временные эпизоды и сохранение направлений на структурной сетке |
| EXISTENCE_CLAIM_STATUS | SUPPORTED для двух синтетических пакетов |
| STRUCTURAL_ROBUSTNESS_CLAIM_STATUS | SUPPORTED_CONDITIONALLY для проверенных условий фиксированных A/B |
| INSTITUTIONAL_SUPERIORITY_CLAIM_STATUS | UNSUPPORTED_BY_DESIGN |
| SELECTION_CONCERN_EDITORIAL_DISPOSITION | DISCLOSE_WELFARE_GA_ORIGIN_AND_MISSING_RUN |
| NEW_SIMULATIONS_EXECUTED | 0 |
| NEW_OPTIMIZATIONS_EXECUTED | 0 |
| SDR_REV518_EDITORIAL_READINESS | READY_FOR_CONDITIONAL_WORDING, подготовлены тексты RU/EN |

Пути к первичным источникам, строки и ограничения сведены в 09_PROVENANCE_CLAIM_LEDGER.csv. Числа по сетке повторно подсчитаны из сохранённых данных DEM-01.

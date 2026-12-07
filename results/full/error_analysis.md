# Розбір промахів пошуку

Режим `+rerank`, повний корпус (1 058 983 статті), 118 dev-питань (`eval_modes.csv`). У 8 питаннях статті, з якої зроблено питання, немає в топ-5. Нижче вони розкладені на три причини. Місце статті вказано серед 50 кандидатів; «—» означає, що її немає і в топ-50.

## 1. Корпус відповідає, але іншою статтею (4 з 8)

Питання загальне, і в мільйоні статей на нього відповідають десятки робіт. Метрика вважає правильною лише одну статтю, тому для користувача це не помилка: знайдені джерела відповідають на питання.

| Питання | Стаття, з якої зроблено питання | Що знайшлося на 1-му місці |
| --- | --- | --- |
| How can federated learning reduce communication costs in fully decentralized networks? | Communication Efficient Federated Learning via Ordered ADMM in a Fully Decentralized Setting | Tram-FL: Reducing Communication and Computation Costs … in Decentralized Federated Learning |
| How can medical multimodal models be made more trustworthy through verifiable anatomical evidence? | Synergistic Perception-Reasoning Governance: Grounding Medical MLLMs with Verifiable Anatomical Evidence | OmniMed-Jev: Calibrating LVLM Confidence for Trustworthy Medical Multimodal Decisions |
| Could a digital library suggest related preprints from what readers open, before those papers have accumulated citations? | Using Access Data for Paper Recommendations on ArXiv.org | Recommending Related Papers Based on Digital Library Access Records (та сама тема, обидві з квітня 2007) |
| Is there a way to avoid repeatedly choosing the same variables while training a support vector machine in small subproblems? | A Novel Model of Working Set Selection for SMO Decomposition Methods | Accelerated Linear SVM Training with Adaptive Variable Selection Frequencies |

Recall@5 занижує реальну якість пошуку. Справжню частку влучань краще міряти оцінкою релевантності джерел (людиною або LLM-суддею), а не збігом з однією статтею.

## 2. Питання іншими словами, ніж стаття (3 з 8)

Питання описує ідею своїми словами або спирається на рідкісні терміни й абревіатури, які BGE погано кодує. Звичайний пошук статтю не знаходить, а HyDE знаходить: LLM спершу пише анотацію в термінах галузі, і вже вона близька до потрібної статті.

| Питання | Стаття | base | +rerank | +hyde | +hyde+rerank |
| --- | --- | ---: | ---: | ---: | ---: |
| How does Minimum Message Length compare to AIC, BIC, and HQ in ARMA model selection? | Minimum Message Length ARMA Model Order Selection | — | — | 1 | 1 |
| Is ambiguity in derivatives equivalent to Carlet-Ding's NB_F parameter? | On the Derivative Imbalance and Ambiguity of Functions | — | — | 1 | 1 |
| How can neighboring motes share the cost of sending a message so that the one with the weakest battery stays online longer? | Lifetime Improvement of Wireless Sensor Networks by Collaborative Beamforming and Cooperative Transmission | — | — | 16 | 15 |

Це і є випадок, для якого потрібен HyDE. Він допомагає точково, але в середньому не дає приросту (див. `eval_modes.md`) і коштує ~5 с на питання, тому за замовчуванням вимкнений. У питанні про MML без HyDE знайшлися зовсім нерелевантні статті (про порівняння VLM і LLM-протоколів), і схожість 0.71 потрапила в зону попередження: інтерфейс показав би, що відповідь ненадійна.

## 3. Reranker зіпсував правильний результат (1 з 8)

| Питання | Стаття | base | +rerank |
| --- | --- | ---: | ---: |
| Which paper determines the computational complexity of finding a stable pair of strategies when two players each have a payoff matrix? | Settling the Complexity of Computing Two-Player Nash Equilibria | 1 | 37 |

Питання описує рівновагу Неша, не називаючи її. BGE зіставляє сенс і ставить статтю першою. Cross-encoder навчений на веб-пошуку MS MARCO, тож він надає перевагу статтям з буквальними збігами слів («complexity», «strategies», «matrix games»). На 118 питаннях reranker піднімає статтю на перше місце значно частіше, ніж опускає (Recall@1 79 → 93), але такі поодинокі втрати є.

## Висновки

- Половина промахів — не помилки системи, а обмеження метрики з однією правильною статтею.
- Справжні промахи пошуку виникають, коли питання не містить термінів статті. Тут допомагає HyDE, і його варто вмикати для довгих описових питань.
- Reranker загалом корисний, але може опустити статтю, коли збіг лише смисловий, а не лексичний.

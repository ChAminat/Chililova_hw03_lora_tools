## Отчёт: LoRA для function calling (Qwen3.5-0.8B)

### 1. Итоговая конфигурация и формат промпта

Базовая модель: `Qwen/Qwen3.5-0.8B`, загружается через `AutoModelForCausalLM` в `float32`, веса фиксированы. 
LoRA-конфигурация: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`, `target_modules` – навешивается на все линейные слои Qwen3.5. 
Обучение: 1 эпоха на 7918 примерах (5000 оригинальных из `train.jsonl` + 2918 синтетических no-tool - генерятся файлом `scripts/make_notool.py`). 

Было проверено четыре системных промпта. Первый, базовый zero-shot. дал 33.00% overall:

```python
SYSTEM_PROMPT_BASE = (
    "You are a tool-calling assistant. Given a user query and a list of "
    "available tools, return a JSON array of calls. Each call has the shape "
    '{"name": <function name>, "arguments": {<args>}}. '
    "If no tool is suitable, return []. "
    "Return ONLY the JSON array, with no explanations or markdown fences.\n\n"
    "Available tools:\n{tools}"
)
```

Второй усилен примером, overall до 41.67%:

```python
SYSTEM_PROMPT = (
    "You are a tool-calling assistant. Given a user query and a list of "
    "available tools, return a JSON array of calls.\n\n"
    "Example output for a query that needs two calls:\n"
    '[{"name": "get_weather", "arguments": {"city": "Paris"}}, '
    '{"name": "get_weather", "arguments": {"city": "London"}}]\n\n'
    "Rules:\n"
    "- Each element MUST be an object with exactly two keys: 'name' (string) and 'arguments' (object).\n"
    "- Do NOT use function names as keys.\n"
    "- Do NOT output bare arguments.\n"
    "- 'arguments' MUST be an object, not an array.\n"
    "- If no tool is suitable, return [].\n"
    "- Return ONLY the JSON array.\n\n"
)
```

В третьем варианте была попытка вынесения условия "If no tool is suitable, return []" в начало для сокращения ошибок на неподходящих списках инструментов. Результат хуже, был откатан: 41.33%. 
Четвёртый **3-shot**, тот же усиленный промпт плюс три пары `query → answers` из `train.jsonl` в `messages` перед текущим запросом, дал 43.67% overall и 97.33% parseable. Данный промпт использовался для обучения LoRA: `SYSTEM_PROMPT` из второго варианта + строка `"Available tools:\n<<TOOLS>>"` с подстановкой примеров через замену `<<TOOLS>>`.

### 2. Эксперименты и выводы

#### Базовые замеры

Базовая модель zero-shot на dev дала 33.00% overall (with tool 28.33%, without tool 51.67%, parseable 69.33%). Основной ошибкой модели было несоотвествие схеме: выдавала голые аргументы `{"token": ...}` вместо `{"name": ..., "arguments": {...}}`. Примеры формата в промпте дали +8.67 п.п. (33.00 → 41.67), но `no tool` упал с 51.67% до 3.33%, так как пример с двумя вызовами перекосил модель в «всегда вызовы». 3-shot добавил +2.00 п.п. (41.67 → 43.67) и поднял parseable до 97.33%, но `no tool` остался 0%, потому что в train нет пустых `answers`, few-shot не может этому научить.

#### Сравнение вариантов


**Равные условия** (1500 примеров, 200 шагов, seed=0):

| name | params | min | peak GB | dev acc |
|---|---|---|---|---|
| `lora_r8_attn_subset` | 2.46M | 38.3 | 3.61 | 56.00% |
| `lora_r16_all_subset` | 10.22M | 39.5 | 3.83 | 59.00% |
| `qlora_r16_all_subset` | 10.22M | 55.9 | 2.10 | 57.00% |

**Финальные конфигурации** (1 эпоха на полном train, другие условия):

| name | params | min | peak GB | dev acc | данные |
|---|---|---|---|---|---|
| `lora_r16_all_full` | 10.22M | 58.2 | 3.83 | 60.67% | 5000 orig |
| `lora_r16_all_notool` | 10.22M | 86.2 | 3.84 | **79.33%** | 5000 orig + 2918 synthetic |

***Ранг и модули.** r=16 + all-linear против r=8 + attention-only:* 
При малом объёме данных r=8 + attention-only почти так же хорош, как r16, увеличавающий кол-во параметров больше, чем в 4 раза.

***Квантизация.*** QLoRA 4-bit заметно снижает пиковую память, но платит за это временем обучения и небольшой потерей точност.Имеет смысл только в сценариях с сильно ограниченной памятью.

**Объём данных.** Переход с 1500 на 5000 примеров даёт скромный прирост за заметно большее время — дальнейшее увеличение данных без no-tool имеет убывающую отдачу.

**Synthetic no-tool.** Добавление синтетических примеров с пустым `answers` даёт кратно больший прирост overall, чем увеличение ранга, объёма данных или QLoRA, при этом `with tool` почти не проседает, а `no tool` поднимается с нуля до почти идеального. Синтетика делалась так: из каждого train-примера удалялись инструменты, вызываемые в `answers`, и ставился `answers: []`; часть примеров при этом отбрасывалась, так как после удаления список `tools` оставался пустым

### 3. Разбор ошибок

У финального адаптера 62 ошибки на 300 примерах dev: 51 неверные аргументы (82%), 6 не та функция или не то число вызовов, 2 calls не разбирается, 2 нет вызова, 1 вызов там, где инструмента нет. Из 60 примеров без подходящего инструмента верно обработано 59 (98.33%).

**d_0035 (устаревшее знание).** «Fetch earnings for Facebook (Meta Platforms Inc.)»: эталон `symb="FB"`, модель `symb="META"`. Meta переименовалась в 2021 году; модель использует актуальный тикер, а датасет хранит исторический.

**d_0041 (галлюцинация ID).** «Related artists of Drake»: эталон `is_id="3TVXtAsR1Inumwj472S9r4"`, модель `is_id="5QyWfZ0BpS2pUyqY3u2nA8"`. В промпте нет соответствия между именем артиста и его Spotify ID, поэтому модель выдумывает ID. В описании `artist_related` дефолт `2w9zwq3AktTeYYMuhMjju8` тоже не Дрейк, так что подсказки для правильного ID нет.

**d_0049 (чувствительность к регистру).** «Historical figures from the 'Renaissance' period»: эталон `name="Renaissance"`, модель `name="renaissance"`. Модель нормализовала регистр к нижнему, а метрика сравнивает строки по точному совпадению.

**d_0050 (подстановка шаблона).** «Create a QR code for my email address, myemail@example.com»: эталон `value="myemail@example.com"`, модель `value="youremail@example.com"`. Второй вызов (`telno`, `123-456-7890`) угадан верно, в первом модель заменила конкретный email пользователя на шаблонный placeholder. Скорее всего, модель «нормализовала» значение из запроса к частому шаблону из обучающих данных, где примеры с email часто выглядят как `user@example.com` или `youremail@example.com`.

**d_0060 (выбор не той функции в составном запросе).** «Calorie and macronutrient distribution for a 90kg, 190cm, 40-year-old male... Also, retrieve the DNA sequence for 'NM_001177961'»: эталон `calculate_calorie_intake(...)` + `get_dna_sequence(...)`, модель выдала `project_population(current_pop=100000, num_years=10, annual_growth=2.5)` + `get_dna_sequence(...)`. Второй вызов угадан верно, ошибочен только первый. Модель не распознала, что «calorie and macronutrient distribution» соответствует `calculate_calorie_intake`, и выбрала `project_population` с похожей числовой структурой аргументов. Значения 100000, 10 и 2.5 не из запроса, это галлюцинированные дефолты. Причина, скорее всего, в длинном составном запросе: модель правильно обработала вторую часть (ДНК), но потеряла первую.
### 4. Ресурсы и ИИ

Оборудование: Google Colab + DeepSeek.
ИИ применен для отладки кода, написания технических скриптов для датасета, а также для поиска оптимального промта
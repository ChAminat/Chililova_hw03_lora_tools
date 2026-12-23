## HW03: LoRA

**ФИО:** Чилилова Аминат Ахмедовна
**Группа:** М05-603в

## Установка

`
pip install -r requirements.txt
`

##### Обучение адаптера
`
python train.py
`

##### Предсказания
```
# базовая модель (qwen3.5-0.8b без адаптера)
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

```
# адаптер
python predict.py --adapter https://huggingface.co/AminatCh/qwen3.5-0.8b-lora-tools --input data/test_inputs.jsonl --output test_answers.jsonl    # адаптер 
```

##### Ссылка на адаптер на HF
https://huggingface.co/AminatCh/qwen3.5-0.8b-lora-tools
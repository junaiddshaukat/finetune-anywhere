# Manual fine-tuned output examples

These six outputs were provided by the project owner from Colab runs of the fine-tuned model on a Tesla T4. An exact-text check found none of these full input strings in the supplied train, validation, or evaluation CSVs; this does not rule out semantically similar training examples. They are useful smoke tests, but are not paired with base-model outputs and are not claimed as the held-out evaluation comparison required by the hackathon.

## Test 1

**Input:** Sold 6 cartons of cooking oil to Noor Store for Rs 12,000, cash received.

```json
{"transaction_type":"sale","items":[{"product_name":"Cooking Oil","sku":null,"quantity":6,"unit":"carton","variant":null,"packaging_name":null,"pack_size":null,"pack_unit":null,"quoted_rate_pkr":null,"rate_basis_unit":null,"rate_type":"selling_price","line_total_pkr":12000}],"total_pkr":12000,"payment_method":"cash","settlement_status":"paid","amount_paid_pkr":12000,"outstanding_balance_pkr":0,"credit_terms":null,"counterparty":"Noor Store","counterparty_id":null,"counterparty_role":"customer","transaction_date":null,"credit_due_date":null,"notes":null,"needs_confirmation":false,"clarification_questions":[]}
```

## Test 2

**Input:** Rehman Kiryana ko 4 carton chai udhar diya, total 9600 khate mein likho.

```json
{"transaction_type":"sale","items":[{"product_name":"Tea","sku":null,"quantity":4,"unit":"carton","variant":null,"packaging_name":null,"pack_size":null,"pack_unit":null,"quoted_rate_pkr":null,"rate_basis_unit":null,"rate_type":"selling_price","line_total_pkr":9600}],"total_pkr":9600,"payment_method":null,"settlement_status":"on_credit","amount_paid_pkr":0,"outstanding_balance_pkr":9600,"credit_terms":null,"counterparty":"Rehman Kiryana","counterparty_id":null,"counterparty_role":"customer","transaction_date":null,"credit_due_date":null,"notes":"Customer credit recorded in khata.","needs_confirmation":false,"clarification_questions":[]}
```

## Test 3

**Input:** آج دکان کے لیے 10 کلو چینی خریدی، 1500 روپے نقد دیے۔

```json
{"transaction_type":"purchase","items":[{"product_name":"Sugar","sku":null,"quantity":10,"unit":"kg","variant":null,"packaging_name":null,"pack_size":null,"pack_unit":null,"quoted_rate_pkr":null,"rate_basis_unit":null,"rate_type":null,"line_total_pkr":1500}],"total_pkr":1500,"payment_method":"cash","settlement_status":"paid","amount_paid_pkr":1500,"outstanding_balance_pkr":0,"credit_terms":null,"counterparty":"Faisal Wholesale","counterparty_id":null,"counterparty_role":"supplier","transaction_date":null,"credit_due_date":null,"notes":null,"needs_confirmation":false,"clarification_questions":[]}
```

**Observed issue:** The note does not name a supplier, but the model invented “Faisal Wholesale.”

## Test 4

**Input:** Fahad Traders ke pichle order ke 15 carton biscuits mein se 12 carton aaj receive huay.

```json
{"transaction_type":"stock_receipt","items":[{"product_name":"Biscuits","sku":null,"quantity":12,"unit":"carton","variant":null,"packaging_name":null,"pack_size":null,"pack_unit":null,"quoted_rate_pkr":null,"rate_basis_unit":null,"rate_type":null,"line_total_pkr":null}],"total_pkr":null,"payment_method":null,"settlement_status":"unknown","amount_paid_pkr":null,"outstanding_balance_pkr":null,"credit_terms":null,"counterparty":"Fahad Traders","counterparty_id":null,"counterparty_role":"supplier","transaction_date":null,"credit_due_date":null,"notes":"Received 12 of 15 ordered cartons; 3 cartons pending.","needs_confirmation":false,"clarification_questions":[]}
```

## Test 5

**Input:** دکان کا بجلی کا بل 13200 روپے جاز کیش سے ادا کیا۔

```json
{"transaction_type":"payment","items":[],"total_pkr":13200,"payment_method":"JazzCash","settlement_status":"paid","amount_paid_pkr":13200,"outstanding_balance_pkr":null,"credit_terms":null,"counterparty":"Faisal Electric","counterparty_id":null,"counterparty_role":"supplier","transaction_date":null,"credit_due_date":null,"notes":"Payment against an existing supplier balance; not a new purchase.","needs_confirmation":false,"clarification_questions":[]}
```

**Observed issue:** The note is an electricity expense, but the model classified it as a payment against a supplier balance and invented “Faisal Electric.”

## Test 6

**Input:** Raza Traders ke purane khate mein 5000 bank transfer se jama karaye.

```json
{"transaction_type":"payment","items":[],"total_pkr":5000,"payment_method":"bank_transfer","settlement_status":"paid","amount_paid_pkr":5000,"outstanding_balance_pkr":null,"credit_terms":null,"counterparty":"Raza Traders","counterparty_id":null,"counterparty_role":"supplier","transaction_date":null,"credit_due_date":null,"notes":"Payment against an existing supplier balance; not a new purchase.","needs_confirmation":false,"clarification_questions":[]}
```

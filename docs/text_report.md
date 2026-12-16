# Text report (Part C)

Python 3.12.10, scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6.

## 1. Text cleaning

`clean_text` lowercases, removes web addresses, @mentions, `order #ORD...` references (before hashtags, so the reference disappears as a whole) and #hashtags, removes punctuation and digits, and tokenises (returns a list). `preprocess` also removes stop words (scikit-learn's English list, **except** not/no/nor/never/cannot, which carry meaning for care routing) and stems.

| original | clean_text | preprocess (stop words removed + stemmed) |
|---|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliver raita absent |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verification stuck cannot continu |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliver urgent |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |

Words from this corpus where stemming and lemmatization differ:

| word | stemmed (chosen) | lemmatized (alternative) | corpus count |
|---|---|---|---|
| received | receiv | received | 86 |
| kindly | kind | kindly | 78 |
| resolve | resolv | resolve | 78 |

**Chosen: stemming.** It needs no dictionary, is instant, and maps inflected forms of the same care concept (delay/delayed/delays, charge/charged) to one feature, which is what a routing classifier needs. Its non-word stems (e.g. 'arriv') are harmless because nobody reads them, whereas a lemmatizer would leave more inflected variants as separate features in a small corpus. The stemmer is written in `src/text.py` (no external library); the lemmatizer used for the comparison is a light, corpus-dictionary-aware one.

Check on all 900 tickets: 0 cleaned outputs contain a URL, mention, hashtag, digit or punctuation.

## 2. Bag of Words and TF-IDF

Vocabulary size (preprocessed tickets): **175**. Fitted on all 900 tickets here, for description only; classifier 1 re-fits its vectoriser on the training tickets alone.

| matrix | shape | zero cells % |
|---|---|---|
| Bag of Words (counts) | (900, 175) | 96.01 |
| TF-IDF (scikit-learn) | (900, 175) | 96.01 |

### Manual TF-IDF for ticket T0545

Original: `I was promised a refund but nothing has come back to my account, very disappointed!!!`

Preprocessed tokens: `['promis', 'refund', 'come', 'account', 'disappoint']`

Term: `refund`

1. count of `refund` in the document = 1; total terms = 5  ->  TF = 1/5 = 0.200000
2. total documents N = 900; documents containing `refund` = 129  ->  IDF = ln(900/129) = 1.942582
3. TF x IDF = 0.200000 x 1.942582 = **0.388516**
4. `tfidf_manual(docs, 0, 'refund')` returns **0.388516**

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term | tf-idf |
|---|---|
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

(scikit-learn's TfidfVectorizer differs slightly: smoothed IDF `ln((1+N)/(1+df))+1` and L2 row normalisation.)

## 3. Class balance

| category | tickets |
|---|---|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## 4. Classifier 1: TF-IDF + logistic regression

Split: 80/20 stratified on category, random_state=42 -> train 720, test 180 (30 per class). Vectoriser fitted on training tickets only; C = 10 fixed in advance.

| column | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.935 | 0.967 | 0.951 | 30 |
| food_quality | 1.000 | 1.000 | 1.000 | 30 |
| late_delivery | 0.967 | 0.967 | 0.967 | 30 |
| payment_failure | 0.938 | 1.000 | 0.968 | 30 |
| refund_status | 1.000 | 0.900 | 0.947 | 30 |
| wrong_or_missing_item | 0.967 | 0.967 | 0.967 | 30 |

**Macro-F1 = 0.9665**

Confusion matrix (rows = true, columns = predicted):

| column | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true food_quality | 0 | 30 | 0 | 0 | 0 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| true wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Row sums: [30, 30, 30, 30, 30, 30]. Saved to `models\ticket_tfidf_v1.pkl`.

## 5. Classifier 2: sentence embeddings + PyTorch network

Embeddings: `all-MiniLM-L6-v2` on lightly cleaned (not stemmed) tickets; matrix has 384 columns (asserted). Network: `Linear(384,128) - ReLU - Dropout(0.3) - Linear(128,6)`; `CrossEntropyLoss` on raw logits and integer labels; Adam, **learning rate 0.001**, **weight decay 1e-4 plus dropout 0.3** (small data, 720 training rows: dropout stops units co-adapting and weight decay keeps weights small, both reduce overfitting); 150 epochs, mini-batches of 32; five-step loop = zero_grad, forward, loss, backward, step. Evaluation uses `model.eval()` and `torch.no_grad()`.

| epoch | train loss | test loss (monitor only) |
|---|---|---|
| 10 | 0.1529 | 0.1266 |
| 20 | 0.0665 | 0.0736 |
| 30 | 0.0404 | 0.0614 |
| 40 | 0.0282 | 0.0570 |
| 50 | 0.0193 | 0.0546 |
| 60 | 0.0182 | 0.0554 |
| 70 | 0.0161 | 0.0527 |
| 80 | 0.0125 | 0.0537 |
| 90 | 0.0133 | 0.0562 |
| 100 | 0.0132 | 0.0560 |
| 110 | 0.0109 | 0.0549 |
| 120 | 0.0103 | 0.0535 |
| 130 | 0.0101 | 0.0553 |
| 140 | 0.0081 | 0.0554 |
| 150 | 0.0087 | 0.0521 |

Train accuracy (eval mode) 1.000 vs test accuracy 0.978. Training loss fell from 0.153 (epoch 10) to 0.009 (epoch 150) while the monitored test loss went from 0.127 to 0.052; the test loss stays close to the training loss and the accuracy gap is small, so there is little overfitting.

| column | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.935 | 0.967 | 0.951 | 30 |
| food_quality | 1.000 | 0.967 | 0.983 | 30 |
| late_delivery | 1.000 | 0.967 | 0.983 | 30 |
| payment_failure | 0.968 | 1.000 | 0.984 | 30 |
| refund_status | 0.967 | 0.967 | 0.967 | 30 |
| wrong_or_missing_item | 1.000 | 1.000 | 1.000 | 30 |

**Macro-F1 = 0.9779**

| column | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| true wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Saved weights to `models\ticket_mlp_v1.pt`.

## 6. Comparison and error analysis

| column | TF-IDF + LR | Embeddings + MLP |
|---|---|---|
| app_or_account | 0.9508 | 0.9508 |
| food_quality | 1.0000 | 0.9831 |
| late_delivery | 0.9667 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9667 | 1.0000 |
| MACRO-F1 | 0.9665 | 0.9779 |

Misclassified test tickets (better classifier first, then the other one's errors; each ticket listed once):

| ticket | made by | text | true | predicted | likely cause |
|---|---|---|---|---|---|
| T0514 | Embeddings + MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | second distracting complaint: the clause 'also the app crashes every time i open the cart' belongs to another category (app_or_account) |
| T0646 | Embeddings + MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | second distracting complaint: the clause 'also i was promised a refund but nothing has come back to my acco' belongs to another category (refund_status) |
| T0091 | Embeddings + MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | second distracting complaint: the clause 'also the promo code field does not load and the screen goes blank' belongs to another category (app_or_account) |
| T0756 | Embeddings + MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | second distracting complaint: the clause 'also the wallet payment did not go through yet money is gone orde' belongs to another category (payment_failure) |
| T0596 | TF-IDF + LR | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | second distracting complaint: the clause 'also they packed the wrong item and forgot the extra side' belongs to another category (wrong_or_missing_item) |
| T0547 | TF-IDF + LR | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | second distracting complaint: the clause 'also transaction declined error but balance reduced' belongs to another category (payment_failure) |
| T0177 | TF-IDF + LR | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | second distracting complaint: the clause 'also the delivery partner is taking forever and the tracker is st' belongs to another category (late_delivery) |

7 distinct errors listed; classifier 1 made 6 test errors, classifier 2 made 4.

**Classifier chosen for routing (Parts E and F): Embeddings + MLP** because it has the higher test macro-F1 and handles paraphrases that share no words. The comparison is made on the test set, the one permitted exception, so the macro-F1 gap is a slightly optimistic estimate.

`classify_ticket(text)` returns `(category, confidence)` from the chosen classifier (confidence = highest class probability).


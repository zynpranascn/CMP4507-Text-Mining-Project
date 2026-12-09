# BÖLÜM 1 — BERTopic Aykırı Nokta (-1) ve Kümeleme Kuralı Teknik Açıklaması

Bu belge, `train_clustering_models.py` (ve denetim öncesi `results/backup_before_audit/phase3_bertopic_semantic_BEFORE_AUDIT.py`) içindeki BERTopic varyantlarının kümeleme, boyut indirgeme ve aykırı nokta (`-1`) ele alma kurallarını kod satırlarıyla açıklar.

---

## 1. 15 Merkez Tam Olarak Nasıl Elde Ediliyor? (K-Means mi, Hangi Uzayda: UMAP mı, SBERT mi, Kaç Boyut?)

15 küme merkezi, `Sentence-BERT` (`sentence-transformers/all-MiniLM-L6-v2`) tarafından üretilen **384 boyutlu** L2-normalize cümle vektörlerinin (`E_train`, boyut: `25.200 × 384`) `TruncatedSVD(n_components=10)` ile indirgendiği düşük boyutlu yoğun (dense) uzay üzerinde doğrudan **`KMeans(n_clusters=15)`** çalıştırılarak elde edilmektedir *(Python 3.14 ortamında `umap-learn` kurulu olmadığı için boyut indirgeme katmanında UMAP yerine `TruncatedSVD(n_components=10)` kullanılmıştır)*.

İki varyant için kümeleme uzayı ve boyutlar (`train_clustering_models.py` satır **253–284**):

1. **Yönlendirmesiz BERTopic (`bertopic_unsup` — 10 Boyutlu Uzay):**
   * **Satır 254–257:** `svd_sem = TruncatedSVD(n_components=10, random_state=seed)` eğitim kümesindeki 384 boyutlu `E_train` matrisine `fit_transform` edilir (`U_tr`, boyut: `25.200 × 10`).
   * **Satır 259–261:** `Z_tr_unsup = normalize(U_tr)` ile her satır L2-normalize edilir (**10 boyutlu** tohumsuz SBERT-SVD uzayı; satır 264'te `assert Z_tr_unsup.shape[1] == 10` ile kontrol edilir).
   * **Satır 267–270:** `bt_unsup = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)` doğrudan `Z_tr_unsup` (`25.200 × 10`) üzerinde `fit_predict` edilerek 15 merkez elde edilir.
2. **Guided BERTopic (`bertopic_guided` — 13 Boyutlu Uzay):**
   * **Satır 201–208:** 3 hedef sınıfın tohum prototip vektörleriyle (`P_seeds`, boyut: `3 × 384`) yorumların `Sentence-BERT` vektörleri çarpılarak `S_train_seed = E_train @ P_seeds.T` (`25.200 × 3` kosinüs benzerliği matrisi) hesaplanır.
   * **Satır 276–279:** 10 boyutlu `U_tr` ile `2.2` ağırlıklı 3 boyutlu `S_train_seed` birleştirilip L2-normalize edilerek `Z_tr_guided = normalize(np.hstack([U_tr, S_train_seed * 2.2]))` (**13 boyutlu** tohum yönlendirmeli SBERT-SVD uzayı; satır 279'da `assert Z_tr_guided.shape[1] == 13`) oluşturulur.
   * **Satır 281–284:** `bt_guided = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)` doğrudan `Z_tr_guided` (`25.200 × 13`) üzerinde `fit_predict` edilerek 15 merkez elde edilir.

---

## 2. HDBSCAN'in Bulduğu 17 / 10 Küme Nihai Atamayı Herhangi Bir Şekilde Etkiliyor mu?

**Hayır, HDBSCAN'in bulduğu 17 (unsup) ve 10 (guided) küme nihai küme atamalarını hiçbir şekilde etkilememektedir.**

* **Kod Kanıtı (`train_clustering_models.py` satır 225–234 vs. satır 267–284):**
  * Satır 225–226'da çalıştırılan `hdb_u = HDBSCAN(...).fit(Z_tr_unsup_diag)` ve `hdb_g = HDBSCAN(...).fit(Z_tr_guided_diag)` yalnızca `hdb_info` sözlüğüne yoğunluk kümesi sayılarını (`17` ve `10`) ve aykırı nokta oranlarını (`0.9248` ve `0.9403`) raporlamak amacıyla çalıştırılmaktadır.
  * `hdb_u.labels_` veya `hdb_g.labels_` dizileri daha sonraki hiçbir satırda `KMeans` başlatması (initialization), merkez hesabı veya tahmin ataması için **kullanılmamaktadır**.
  * Nihai küme atamaları (`c_tr_btu`, `c_va_btu`, `c_te_btu` ve `c_tr_btg`, `c_va_btg`, `c_te_btg`) tamamen bağımsız olarak `KMeans(n_clusters=15)` modelinin `.fit_predict()` ve `.predict()` çağrılarından gelmektedir.

---

## 3. Bu "En Yakın Merkeze Ata (K-Means K=15)" Kuralı Denetimden ÖNCEKİ Kodda Var mıydı, Yoksa Bu Çalıştırmada mı Eklendi?

**Bu kural denetimden ÖNCEKİ ilk kodda da (`results/backup_before_audit/phase3_bertopic_semantic_BEFORE_AUDIT.py`) birebir aynı şekilde vardı; bu çalıştırmada yeni eklenmemiştir.**

Denetim öncesi kod (`results/backup_before_audit/phase3_bertopic_semantic_BEFORE_AUDIT.py`, satır **187–199**) ile mevcut kod (`train_clustering_models.py`, satır **225–284**) karşılaştırması:

```python
# --- DENETİM ÖNCESİ KOD: results/backup_before_audit/phase3_bertopic_semantic_BEFORE_AUDIT.py (Satır 187-199) ---
hdb = HDBSCAN(min_cluster_size=90, min_samples=15, metric="euclidean")
hdb_labels = hdb.fit_predict(Z_train)
n_hdb_clusters = len(set(hdb_labels) - {-1})
outlier_rate = float(np.mean(hdb_labels == -1))
print(f"  Initial HDBSCAN discovered {n_hdb_clusters} dense clusters (Outlier rate={outlier_rate*100:.1f}%)")

N_TOPICS = 15
bertopic_clusterer = KMeans(n_clusters=N_TOPICS, random_state=RANDOM_SEED, n_init=15, max_iter=300)
c_train_bt = bertopic_clusterer.fit_predict(Z_train)
c_test_bt = bertopic_clusterer.predict(Z_test)
c_gold_bt = bertopic_clusterer.predict(Z_gold)
```

```diff
--- a/results/backup_before_audit/phase3_bertopic_semantic_BEFORE_AUDIT.py (satır 187-199)
+++ b/train_clustering_models.py (satır 225-270)
@@ Kümeleme Algoritması Karşılaştırması @@
- hdb_labels = hdb.fit_predict(Z_train) # Sadece n_hdb_clusters ve outlier_rate loglamak için kullanıldı
- bertopic_clusterer = KMeans(n_clusters=15, random_state=RANDOM_SEED, n_init=15, max_iter=300)
- c_train_bt = bertopic_clusterer.fit_predict(Z_train) # Z_train içinde S_train_seed * 1.8 vardı
- c_test_bt = bertopic_clusterer.predict(Z_test)
+ hdb_u = HDBSCAN(...).fit(Z_tr_unsup_diag) # Sadece hdb_info loglamak için kullanıldı
+ bt_unsup = KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)
+ c_tr_btu = bt_unsup.fit_predict(Z_tr_unsup) # Z_tr_unsup (10B) içinde S_train_seed YOK
+ c_te_btu = bt_unsup.predict(Z_te_unsup)
```

Görüldüğü üzere, denetim öncesinde de `hdb_labels` yalnızca tanı/loglama için hesaplanıyor, nihai 15 konuya atama işlemi doğrudan `KMeans(n_clusters=15)` ile yapılıyordu. Denetimde değişen şey kümeleme algoritması değil; `Unsupervised BERTopic` uzayından `S_train_seed` tohum benzerliklerinin çıkarılması ve `Guided BERTopic`'te denetimli `LogisticRegression` yerine küme $\rightarrow$ sınıf eşlemesinin kullanılmasıdır.

---

## 4. Yönlendirmesiz Varyant (`bertopic_unsup`) ile `TF-IDF + K-Means (K=15)` Arasındaki Fark Tam Olarak Nedir?

Her iki model de kümeleme aşamasında `KMeans(n_clusters=15)` ve eşleme aşamasında aynı kuralı kullanmaktadır. Aralarındaki fark yalnızca **metin ön işleme, vektör temsili ve boyut indirgeme** katmanlarındadır:

| Bileşen | `TF-IDF + K-Means (K=15)` (`kmeans_k15`) | `Yönlendirmesiz BERTopic (K=15)` (`bertopic_unsup`) |
| :--- | :--- | :--- |
| **1. Girdi Metni & Ön İşleme** | `track_a_lexical` (`phase1_preprocessing.py` satır 90–120): Stop-word'ler ve uygulama adları silinmiş, çekim ekleri lemmatize edilmiş, olumsuzluk bigramları (`not_work`) birleştirilmiş kelime dizisi. | `track_b_semantic` (`phase1_preprocessing.py` satır 122–128): Doğal cümle yapısı, kelime sırası ve stop-word'ler korunmuş, yalnızca URL'ler temizlenmiş ve uygulama adları `"the app"` ile maskelenmiş ham cümle. |
| **2. Vektör Temsili (Representation)** | `TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=5, max_df=0.85, sublinear_tf=True)` ile üretilen **5.000 boyutlu seyrek (sparse) kelime/bigram frekans matrisi** (`X_train_tfidf`). | `Sentence-BERT` (`all-MiniLM-L6-v2`, `max_seq_length=64`) Transformer modeliyle üretilen **384 boyutlu yoğun (dense) bağlamsal cümle vektörleri** (`E_train`). |
| **3. Boyut İndirgeme** | **Yok** (Doğrudan 5.000 boyutlu seyrek TF-IDF matrisi üzerinde kümeleme yapılır). | `TruncatedSVD(n_components=10, random_state=seed)` ile 384 boyuttan **10 boyuta** indirgenir ve satır bazında L2-normalize edilir (`Z_tr_unsup = normalize(U_tr)`). |
| **4. Kümeleme Algoritması** | `KMeans(n_clusters=15, random_state=seed, n_init=10, max_iter=300)` (`X_train_tfidf` üzerinde). | `KMeans(n_clusters=15, random_state=seed, n_init=15, max_iter=300)` (`Z_tr_unsup` üzerinde). |
| **5. Küme → Kategori Eşleme Kuralı** | **Birebir aynı (`map_clusters_to_categories_non_star`):** Yalnızca eğitim kümesindeki `label_source != "star_only"` olan kayıtların çoğunluk etiketi. | **Birebir aynı (`map_clusters_to_categories_non_star`):** Yalnızca eğitim kümesindeki `label_source != "star_only"` olan kayıtların çoğunluk etiketi. |

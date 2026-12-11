# Pipeline Roadmap: Tu Nguon Du Lieu Den He Thong Goi Sach

Tai lieu nay mo ta pipeline end-to-end cua du an, tinh trang hien tai va
kich ban chuyen sang mot ung dung co the chay, kiem thu va nang cap.

## 1. Muc Tieu Nguoi Doc

Sau khi doc tai lieu nay, nguoi khac co the:

- Biet du lieu dau vao va dau ra cua tung giai doan.
- Chay lai toan bo quy trinh theo thu tu.
- Tim notebook hoac module phu trach tung buoc.
- Hieu cach du lieu di tu file CSV den goi y sach.
- Biet step nao chua san sang va step nao can lam tiep.

## 2. Tong Quan Pipeline

```text
CSV goc
  -> Nap du lieu
  -> Lam sach du lieu
  -> Tao cac truong van ban
  -> Trich xuat TF-IDF
  -> Giam chieu bang SVD/LSA
  -> Phan cum sach
  -> Gan nhan cam xuc/the loai
  -> Tao vector va index
  -> Tim sach tuong tu
  -> Loc va sap xep ket qua
  -> Hien thi bang Gradio
```

## 3. Cau Truc Du An

```text
data/raw/
  books.csv

data/intermediate/
  missing_authors.csv
  missing_authors_filled.csv
  missing_categories.csv
  missing_categories_filled.csv

data/processed/
  books_cleaned.csv
  books_cleaned_v2.csv
  books_with_clusters.csv
  books_with_emotions.csv
  category_emotional_book_recommender.csv

artifacts/vector_db/book_vector_db_ml/
  tfidf_vectorizer.pkl
  tfidf_matrix.npy
  chroma.sqlite3
  cac collection directory cua ChromaDB

notebooks/book-recommender/
  - Book_Recommender_Project_Source_Code.ipynb  [pipeline chinh]
  - Project_Summary_Report.ipynb               [tong hop]
  - UI.ipynb                                    [giao dien va vector database]
  - book_recommender_chromadb_colab.ipynb       [TF-IDF + ChromaDB]
  - vectorsearch.ipynb                          [thu nghiem vector search]

notebooks/experiments/
  - category_explorer.ipynb
  - category_explorer_rewritten.ipynb
  - data_explorer.ipynb
  - filter_by_emotions.ipynb

notebooks/other/
  - File 5_ Project Source Code.ipynb

report.md
pipeline_roadmap.md
```

## 4. Pipeline Hien Tai

### Stage 1: Chuẩn bị moi truong

Muc dich:

- Cai dat thu vien va tao moi truong Jupyter/Google Colab.
- Doc du lieu tu Google Drive hoac duong dan workspace.

Thu vien duoc notebook su dung:

- pandas va numpy cho du lieu.
- scikit-learn cho TF-IDF, SVD, clustering va metrics.
- hdbscan cho HDBSCAN clustering.
- chromadb cho vector database.
- gradio cho giao dien.
- matplotlib va seaborn cho truc quan hoa.

Dau ra:

- Moi truong Notebook san sang.
- Duong dan nguon du lieu da duoc xac dinh.

Trang thai:

- Phan lon notebook van phu thuoc Google Colab.
- Chua co `pyproject.toml`, `requirements.txt` hoac khoa phien ban tong the.

### Stage 2: Nap du lieu goc

Muc dich:

- Doc `data/raw/books.csv`.
- Hieu cac cot va kich thuoc du lieu.

Dau vao:

```text
isbn13
isbn10
title
subtitle
authors
categories
thumbnail
description
published_year
average_rating
num_pages
ratings_count
```

Dau ra:

- DataFrame 6810 dong va 12 cot.
- Danh sach cac gia tri thieu va ban ghi trung lap.

Tieu chi kiem tra:

- Tong so dong phai la 6810 cho ban dau.
- Khong coi ban ghi trung lap la loi neu chua co khoa sach duy nhat.
- Ghi nhan so gia tri thieu theo tung cot.

### Stage 3: Kiem tra va lam sach du lieu

Muc dich:

- Xoa du lieu khong du de phan tich.
- Dien cac truong authors va categories neu co the.
- Hop nhat title va subtitle thanh mot truong van ban.
- Chuan hoa description va cac truong danh muc.

Quy trinh lam sach:

1. Chon cot phuc vu mo hinh va hien thi.
2. Hop nhat title va subtitle.
3. Tim va tach cac ISBN13 bi ghi trong description neu co.
4. Chuan hoa text: xoa HTML, ky tu thua va khoang trang.
5. Loc ban ghi thieu description.
6. Dien authors va categories tu nguon hoac quy tac bo sung.
7. Loai ban ghi khong con du thong tin.
8. Xuat du lieu da lam sach.

Dau ra:

- `data/processed/books_cleaned.csv`: 6383 dong.
- `data/processed/books_cleaned_v2.csv`: 6377 dong.

Quy tac nghiem:

- Khong lam thay doi ISBN.
- Khong ghi de du lieu goc.
- Ghi lai ly do moi ban ghi bi loai.
- Moi buoc lam sach phai sinh ra vi du truoc/sau.

### Stage 4: Tao dac trung van ban

Muc dich:

- Bien description va cac thong tin van ban thanh vector so.

Cach hien tai:

- TF-IDF tach thong tin thanh cac token.
- Bo cac stop word thong dung va stop word rieng cua du an.
- Trich xuat ma tran danh sach sach x tu tu.
- L2 normalize vector.

Cong thuc y tuong:

```text
van_ban_sach = title + description + category + author
tfidf_vector = TF-IDF(van_ban_sach)
tfidf_vector = L2Normalize(tfidf_vector)
```

Dau ra:

- `artifacts/vector_db/book_vector_db_ml/tfidf_vectorizer.pkl`.
- `artifacts/vector_db/book_vector_db_ml/tfidf_matrix.npy`.
- Ma tran TF-IDF co so dong tuong ung voi sach hop le.

Tieu chi kiem tra:

- Ma tran khong rong.
- So dong vector bang so sach trong bang dau ra.
- Khong co vector NaN hoac Infinity.
- Cung dau vao phai sinh cung vector sau khi khoa seed va tham so.

### Stage 5: Giam chieu

Muc dich:

- Giam kich thuoc ma tran TF-IDF.
- Duy tri cau truc van ban quan trong cho clustering.

Hai cach duoc thu nghiem:

- Truncated SVD hay LSA.
- Normalizer sau SVD hoac TF-IDF ma tran.

Dau ra:

- Ma tran chieu thap dung cho clustering.
- Tai lieu truc quan hoa bang TSNE hoac UMAP trong cac notebook thu nghiem.

Luu y:

- SVD co thang random state can duoc khoa.
- Khong dung ket qua truc quan de suy dien cuoi cung neu co the khong the
  phuc tac.

### Stage 6: Phan cum sach

Muc dich:

- Nhom cac sach co muc dich, chu de hoac noi dung tuong dong.

Cac thuat toan duoc thu nghiem:

- K-Means.
- HDBSCAN.
- Agglomerative Clustering.
- DBSCAN.
- Gaussian Mixture.
- Birch.

Metric danh gia:

- Silhouette Score.
- Davies-Bouldin Score.
- Calinski-Harabasz Score.
- So cluster va ty le diem nhiem.
- Phan tich mau sach trong tung cluster.

Dau ra:

- `data/processed/books_with_clusters.csv`.

Ket qua phan cum phai duoc kiem tra bang:

- Bang kich thuoc moi cluster.
- Mot so sach dai dien moi cluster.
- Khong co cluster la mot mau ngau nhien duy nhat.
- Metrics phai keo theo kha nang giai thich, khong chi so diem cao.

### Stage 7: Tao nhan cam xuc

Muc dich:

- Gan nhan cho sach theo cam xuc hoac su muon do.

Mac dinh co the thu nghiem:

```text
Angry
Surprise
Sad
Fear
Joy
Disgust
Trust
Anticipation
```

Hai huong trien khai:

1. Muc cam xuc duoc gan bang tap quy tac hoac mau.
2. LinearSVC voi TF-IDF va dau ra decision score cho bai toan multi-label.

Dau ra:

- `data/processed/books_with_emotions.csv`.
- `data/processed/category_emotional_book_recommender.csv`.

Tieu chi dat chat:

- Moi hang co van ban hop le hoac loi cua tap mau duoc ghi ro.
- Co calibration neu can lay xac suat thay vi decision score.
- Label duoc lay tu dau vao nao phai co nguon duoc ghi lai.

### Stage 8: Xay vector database

Muc dich:

- Luu vector va metadata de truy van sach.

Hai back-end duoc thu nghiem:

1. TF-IDF bang cosine similarity trong bo nho hoac ma tran `.npy`.
2. ChromaDB dung SQLite va cac collection directory.

Dau ra:

- `chroma.sqlite3`.
- `tfidf_vectorizer.pkl`.
- `tfidf_matrix.npy`.
- ChromaDB collection directories.

Muc lieu vector database chi nen dung sau khi:

- Ma tran vector da co trung dung.
- Sach va metadata co cung thu tu.
- Ma cartesian qua ID hoac ISBN da duoc kiem tra.

### Stage 9: Tim sach tuong tu

Muc dich:

- Nhan query hoac sach dau vao, tra ve danh sach sach lien quan.

Tieu dau vao:

```text
Chu de tu khoa
Mot quyen sach tham chieu
The loai
Cam xuc mong muon
```

Quy trinh truy van:

1. Chuan hoa query.
2. Bien doi query bang cung TF-IDF vectorizer.
3. Tinh cosine similarity hoac truy van ChromaDB.
4. Loc theo the loai/cam xuc neu co yeu cau.
5. Loai sach dau vao neu de xuat sach tuong tu.
6. Sap xep giam dan theo diem.
7. Tra ve ten sach, tac gia, the loai, mo ta ngan va diem.

Dau ra hien tai:

- Danh sach sach tuong tu trong notebook.
- UI Gradio o buoc tiep theo.

Tieu chi kiem tra:

- Query rong phai tra ve loi ro rang.
- Sach khong ton tai phai khong crash.
- Ket qua phai co ID duy nhat.
- Ket qua phai chong lap.
- Lai suat goi y co the do bang thu cong va metric ben duoi.

### Stage 10: Loc va ranking

Muc dich:

- Tang chat luong goi y va dua ket qua phu hop yeu cau nguoi dung.

Nguon ranking:

- Cosine similarity.
- Diem cam xuc.
- Category match.
- Danh gia sach.
- So luong danh gia neu duoc dung.

Luu y:

- Khong dung dien rating de thay the tiep do content.
- Neu ket hop ranking, moi diem can duoc ghi va dat trong mot cong thuc doc.
- Tiep tuc giu cau truc dau ra thong nhat.

### Stage 11: Giao dien Gradio

Muc dich:

- Nguoi dung nhap query va nhan danh sach sach.

UI hien tai co du:

- Nhap text.
- Loc theo category hoac emotion.
- Goi TF-IDF/cosine or vector database.
- Hien thi sach duoc goi y.

Dau ra:

- Demo local hoac notebook/Colab.
- Chua phai la ung dung production.

Tieu chi san sang UI:

- Co vi du mac dinh.
- Co thong bao khi khong co ket qua.
- Co loading state.
- Khong lo loi traceback cho nguoi dung.
- Log loi va request o may chu.

## 5. Roadmap Chuyen Sang Ma Nguon Production

### Phase 1: Hoa chuong trinh hien tai

Tap trung:

- Chon notebook `Book_Recommender_Project_Source_Code.ipynb` lam pipeline chinh.
- Them `pyproject.toml` hoac `requirements.txt`.
- Them seed va tham so cau hinh.
- Loai bo duong dan Google Drive cung.
- Dinh nghia lenh build du lieu va vector database.

Lenh mong muon sau nay:

```text
python -m book_recommender ingest
python -m book_recommender clean
python -m book_recommender build-index
python -m book_recommender evaluate
python -m book_recommender serve
```

Thanh cong khi:

- Canh 1 lenh build cua minh sinh lai du lieu va vector index.
- Cau hinh duoc thay doi ma khong sua notebook.

### Phase 2: Tach thanh module

Cau truc muc tieu:

```text
src/book_recommender/
  config.py
  data/
    ingest.py
    clean.py
    validate.py
  features/
    tfidf.py
  models/
    clustering.py
    emotions.py
    retrieval.py
  app/
    gradio_app.py
```

Trach nhiem module:

- `config.py`: duong dan, tham so, seed.
- `ingest.py`: doc va hop nhat du lieu.
- `clean.py`: lam sach sach.
- `validate.py`: kiem tra schema va gia tri bat thuong.
- `tfidf.py`: vectorizer va cosine index.
- `clustering.py`: cluster va metrics.
- `emotions.py`: emotion model.
- `retrieval.py`: truy van va ranking.
- `gradio_app.py`: giao dien nguoi dung.

### Phase 3: Data contract va tests

Test bat buoc:

- Du lieu goc chua danh sach cot mong muoi.
- Ban ghi trung lap duoc xu ly dung.
- Text rong duoc loc.
- Vector cho cung dau vao co the duoc phuc tac.
- Ma tran vector khong co NaN/Infinity.
- Query rong tra ve loi mong muoi.
- Query khong ro tra ve danh sach rong hoac thong bao ro rang.
- Ket qua khong trung lap.
- UI ket noi dung code retrieval da test.

### Phase 4: Khung evaluation

Bo du lieu danh gia can:

- Mot so query mau.
- Mot danh sach sach lien quan tuong ung.
- Ket qua nao duoc coi la sai.
- Recommendation metric.

Metric:

- Precision@K.
- Recall@K.
- NDCG@K.
- So sach it nhieu se bi trung lap.
- Query khong co ket qua.

### Phase 5: Chi phoi model va du lieu

- Xet du lieu lon khong vao Git neu khong can.
- Luon sinh artifact tu data va script co the phuc tac.
- Luu model version, data version va tham so vectorizer.
- Ghi lich su build voi ngay, commit va seed.
- Neu dung ChromaDB, luu du lieu va schema duoc kiem tra.

### Phase 6: San sang van hanh

- Build va test tu moi truong sach.
- CI cho format, lint va test.
- Logging va monitoring query.
- Health check cho app.
- Xac dinh no-result va latency budget.
- Tai lieu de chay local va deploy.

## 6. Thu Tu Chay Moi Khi Trien Khai Lai

### Pipline thu cong hien tai

1. Mo notebook pipeline chinh.
2. Cai thu vien can thiet.
3. Mount Google Drive neu notebook yeu cau.
4. Nap `books.csv`.
5. Chay data cleaning.
6. Chay TF-IDF va LSA.
7. Chay thu nghiem clustering.
8. Chon cluster phu hop.
9. Tao emotion fields neu can.
10. Build TF-IDF/ChromaDB.
11. Chay retrieval va UI.

### Pipeline muc tieu

```text
data/raw/books.csv
  -> validate
  -> clean
  -> write processed CSV
  -> fit TF-IDF
  -> build vectors
  -> build index
  -> evaluate retrieval
  -> run Gradio
```

## 7. Cach Doc Cac Notebook

### Duong chinh

Nguoi moi nen doc:

1. `notebooks/book-recommender/Book_Recommender_Project_Source_Code.ipynb`
2. `notebooks/book-recommender/Project_Summary_Report.ipynb`
3. `notebooks/book-recommender/UI.ipynb`

### Kiem tra thuat toan

Doc tiep:

1. `notebooks/experiments/category_explorer_rewritten.ipynb`
2. `notebooks/experiments/filter_by_emotions.ipynb`
3. `notebooks/experiments/category_explorer.ipynb`

### Ngoai pham vi sach

`notebooks/other/File 5_ Project Source Code.ipynb` la bai toan regression
chi phi bao hiem. Khong duoc dung no lam nguon du lieu cho recommender.

## 8. Checklist Hoan Tat Du An

### Du lieu

- [ ] Raw data co file checksum.
- [ ] Cleaning co truoc/sau va ly do loai sach.
- [ ] Processed data co schema test.
- [ ] Du lieu va artifact co duong lineage ro rang.

### Feature

- [ ] TF-IDF co tham so khoa va version.
- [ ] SVD hoac LSA co seed va tham so dieu chinh.
- [ ] Vector khong co NaN/Infinity.
- [ ] Vector order khop voi sach.

### Model

- [ ] Clustering co metric va mau dai dien.
- [ ] Emotion pipeline co evaluation.
- [ ] Ranking can co quy tac goi y ro rang.

### Ung dung

- [ ] Gradio goi chung retrieval API.
- [ ] Co query vi du.
- [ ] Co empty-state va error handling.
- [ ] Co latency va logging.

### Mo hinh van hanh

- [ ] README duoc cap nhat.
- [ ] Dependency manifest ton tai.
- [ ] Test va CI chay duoc.
- [ ] Build artifact co the lap lai.
- [ ] Bao cao ket qua duoc luu tren moi phien ban.

## 9. Dinh Nghia Hoan Thanh

Du an dat "hoan thanh" khi nguoi dung moi co the:

1. Cai moi truong tu file dependency.
2. Chay lenh lam sach du lieu.
3. Sinh lai TF-IDF va index.
4. Chay tool eval.
5. Chay app Gradio.
6. Tim sach bang mot query va nhan ket qua hop ly.
7. Chay test va thay tat ca deu pass.

Neu moi buoc tren khong lap lai duoc tu source va du lieu versioned, pipeline van
con o muc prototype va can tiep tuc hoan thien.

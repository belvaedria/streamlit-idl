"""Streamlit • Segmentasi pelanggan Online Retail."""
import numpy as np

import streamlit as st
from segmentation import (ROOT, MODELS, DATA, FEATURES, NAMES, START, END, REFERENCE,
                          load_assets, evaluate, simulate)
from segment_profiles import profiles
from visual import (LOGO, icon, num, pct, cluster, dot, metric, ring, scatter)

st.set_page_config(page_title="Ritel · Segmentasi pelanggan", page_icon="📊", layout="wide")
st.html(ROOT / "style.css")


@st.cache_resource(show_spinner="Memeriksa model dan data…")
def assets(version):
    return load_assets()


@st.cache_data(show_spinner="Menghitung skor untuk pelanggan yang sama…")
def common_scores(X, labels):
    common = np.logical_and.reduce([y != -1 for y in labels.values()])
    return {key: evaluate(X, y, common) for key, y in labels.items()}


try:
    version = tuple((f.name, f.stat().st_mtime_ns) for folder in (DATA, MODELS)
                    for f in sorted(folder.iterdir()) if f.is_file())
    raw, scaled, scaler, models, info = assets(version)
except Exception as e:
    st.error(f"Data atau artefak belum siap. {e}")
    st.info("Periksa folder data dan models.")
    st.stop()

n = len(raw)
segments = {k: profiles(raw, scaled, k, m.labels_) for k, m in models.items()}
ss = st.session_state
ss.setdefault("page", "ringkasan")
ss.setdefault("algorithm", "dbscan")
ss.setdefault("same", False)
ss.setdefault("axes", "Recency × Monetary")
ss.setdefault("log", True)
ss.setdefault("dim", "2D")
ss.setdefault("sample", (10, 12, 4500.0))
ss.setdefault("submitted", False)


def visit(page):
    ss.page = page


def keep(widget, field):
    if ss[widget] is not None:
        ss[field] = ss[widget]


def nav():
    with st.container(key="top"):
        with st.container(key="topInner", horizontal=True, vertical_alignment="center"):
            st.html(LOGO, width="content")
            with st.container(key="menu", horizontal=True, width="content", gap=None):
                for key, title, glyph in [("ringkasan", "Ringkasan", "space_dashboard"),
                                           ("profil", "Profil Segmen", "group"),
                                           ("simulasi", "Simulasi", "science")]:
                    st.button(title, key="go"+key, type="primary" if ss.page == key else "tertiary",
                              icon=f":material/{glyph}:", on_click=visit, args=(key,))
            st.html(f'<div class="dataset">{icon("database", 16)} Online Retail</div>')


def heading(title, subtitle):
    st.html(f"""<div class="heading"><div><h1>{title}</h1><p>{subtitle}</p></div>
    <div class="period" title="Periode transaksi">{icon("calendar", 17)}
    <span>1 Des 2010 <span class="dash">–</span> 9 Des 2011</span></div></div>""")


def choose_algorithm(widget):
    ss[widget] = ss.algorithm
    st.selectbox("Algoritma", list(models), format_func=NAMES.get, disabled=len(models)==1,
                 label_visibility="collapsed", key=widget,
                 on_change=keep, args=(widget, "algorithm"))


def desc(key):
    m = models[key]
    if key == "dbscan":
        return f"ε = {num(m.eps, 3).rstrip('0').rstrip(',')} · min_samples = {m.min_samples}"
    if key == "kmeans":
        return f"k = {m.n_clusters} · {m.n_init} inisialisasi"
    return f"{m.linkage.capitalize()} · {m.n_clusters_} cluster"


def badge(key):
    status = "Aktif" if key in models else "Menunggu model"
    return f'<span class="tag {"warm" if key not in models else "soft"}">{status}</span>'


def best(scores, field):
    valid = [k for k in scores if scores[k][field] is not None]
    rank = max if field == "silhouette" else min
    return rank(valid, key=lambda k: scores[k][field]) if valid else None


def kpis(scores):
    def result(field, label, symbol, tone):
        key = best(scores, field)
        value = num(scores[key][field], 4) if key else "—"
        note = f'{NAMES[key]} {badge(key)}' if key else "Skor tidak tersedia"
        return metric(label, value, note, symbol, tone)

    items = [metric("Total pelanggan", num(n), "Pelanggan unik", "users", "blue"),
             metric("Total transaksi", num(raw.Frequency.sum()),
                    num(raw.Frequency.mean(), 2)+" transaksi per pelanggan", "bag", "green"),
             result("silhouette", "Silhouette tertinggi" if len(models) > 1 else "Silhouette", "score", "purple"),
             result("dbi", "DBI terendah" if len(models) > 1 else "Davies-Bouldin Index", "layers", "amber")]
    st.html(f'<div class="kpis">{"".join(items)}</div>')


def plot_section():
    k = ss.algorithm
    with st.container(key="plots"):
        main, side = st.columns([1.95, 1], gap="small")
        with main, st.container(key="scatter", border=True):
            with st.container(key="plotbar", horizontal=True, vertical_alignment="center", gap="small"):
                st.html("<h3>Sebaran pelanggan</h3>")
                with st.container(width=159, key="algo"):
                    choose_algorithm("modelPlot")
                ss.dimension = ss.dim
                st.segmented_control("Dimensi", ["2D", "3D"], key="dimension",
                                     label_visibility="collapsed", on_change=keep,
                                     args=("dimension", "dim"))
                with st.popover("", icon=":material/tune:", help="Atur sumbu dan skala"):
                    st.markdown("**Pengaturan grafik**")
                    ss.axesWidget = ss.axes
                    st.selectbox("Sumbu X × Y", ["Recency × Monetary", "Frequency × Monetary",
                                                "Recency × Frequency"], key="axesWidget",
                                 disabled=ss.dim == "3D", on_change=keep, args=("axesWidget", "axes"))
                    ss.logWidget = ss.log
                    st.toggle("Skala logaritmik", key="logWidget", on_change=keep, args=("logWidget", "log"))
                    st.caption("Skala hanya memengaruhi tampilan grafik.")
            fig = scatter(raw, models[k].labels_, segments[k], ss.dim, ss.axes.split(" × "), ss.log)
            st.plotly_chart(fig, theme=None, key="rfm-plot",
                            config=dict(displaylogo=False, scrollZoom=False, responsive=True,
                                        modeBarButtonsToRemove=["lasso2d", "select2d"]))
            st.html(f'<div class="hint">{icon("info",15)} Skala {"logaritmik" if ss.log else "linear"} · '
                    'Klik legenda untuk menyaring titik pada grafik.</div>')
        with side:
            st.html(ring(segments[k], n, NAMES[k]))


def download_results():
    output = raw.copy()
    for k, m in models.items():
        output[NAMES[k]] = m.labels_
        output["Segmen "+NAMES[k]] = [segments[k][v]["name"] for v in m.labels_]
        output["Status "+NAMES[k]] = info[k]["status"]
    st.download_button("Unduh CSV", output.to_csv(float_format="%.2f").encode("utf-8-sig"),
                       "segmen_pelanggan.csv", "text/csv", icon=":material/download:", on_click="ignore")


def comparison(scores):
    with st.container(border=True, key="comparison"):
        with st.container(horizontal=True, vertical_alignment="center", key="tablebar"):
            st.html("<h3>Perbandingan algoritma</h3>")
            if len(models) > 1:
                ss.commonWidget = ss.same
                st.toggle("Sampel sama", key="commonWidget", on_change=keep, args=("commonWidget", "same"),
                          help="Hitung skor pada pelanggan yang mendapat cluster di semua model aktif.")
            download_results()
        rows = ""
        for key, title in NAMES.items():
            if key not in models:
                rows += (f'<tr><td><b>{title}</b></td><td>{badge(key)}</td>'
                         + '<td>—</td>' * 5 + '</tr>')
                continue
            s = scores[key]
            symbol, tone = {"dbscan": ("dots","blue"), "kmeans": ("target","green"),
                            "agglomerative": ("tree","purple")}[key]
            def cell(field):
                css = 'class="best"' if key == best(scores, field) else ""
                return f'<td><span {css}>{num(s[field],4)}</span></td>'
            noise = f'{num(s["noise"])} ({pct(s["noise"],n)})' if key == "dbscan" else "—"
            rows += f"""<tr><td><div class="model-name"><span class="ico {tone}">{icon(symbol,18)}</span>
                <div><b>{title}</b><small>{desc(key)}</small></div></div></td><td>{badge(key)}</td>
                <td>{len(segments[key])-int(-1 in segments[key])}</td><td>{noise}</td>
                <td>{num(s['n'])}</td>{cell('silhouette')}{cell('dbi')}</tr>"""
        st.html(f"""<div class="scroll"><table><thead><tr><th>Algoritma</th><th>Status</th>
          <th>Cluster</th><th>Noise</th><th>Dinilai</th><th>Silhouette ↑</th>
          <th>Davies-Bouldin ↓</th></tr></thead><tbody>{rows}</tbody></table></div>""")
        note = ("Semua algoritma memakai pelanggan yang sama, setelah noise DBSCAN dikeluarkan dari semua model."
                if ss.same else "Skor DBSCAN mengecualikan noise. Aktifkan “Sampel sama” untuk membandingkan skor pada pelanggan yang sama.")
        if len(models) == 1:
            note = "Skor DBSCAN dihitung pada pelanggan yang masuk cluster. Noise dikecualikan."
        st.html(f'<div class="hint">{icon("info",16)}{note}</div>')
    with st.expander("Cara membaca hasil dan sumber data"):
        st.markdown(f"""
**Silhouette** mendekati 1 jika pelanggan lebih dekat dengan anggota cluster sendiri dibandingkan cluster lain.
**Davies-Bouldin Index (DBI)** lebih rendah bila cluster relatif kompak dan terpisah.
Keduanya dihitung di ruang RFM terstandardisasi. Nilai terbaik di kartu mengikuti pilihan sampel pada tabel.
Jumlah cluster, noise, dan profil selalu memakai data lengkap.

**Data** berasal dari [Online Retail, D. Chen (UCI, 2015)](https://doi.org/10.24432/C5BW33),
lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Rentang faktur {START} hingga {END}. Recency dihitung per {REFERENCE}.
Frequency menghitung faktur pembelian unik per pelanggan. Monetary menjumlahkan nilai pembelian produk
dalam pound sterling setelah penyaringan. CustomerID hanya dipakai untuk identifikasi.
""")


def overview():
    scores = (common_scores(scaled, {k: m.labels_ for k, m in models.items()}) if ss.same
              else {k: meta["scores"] for k, meta in info.items()})
    subtitle = ("Bandingkan segmentasi RFM dari DBSCAN, K-Means, dan Agglomerative." if not ss.same else
                f"Skor memakai sampel yang sama · {num(scores['dbscan']['n'])} pelanggan tanpa noise DBSCAN.")
    heading("Segmentasi Pelanggan", subtitle)
    kpis(scores)
    plot_section()
    comparison(scores)


def detail():
    heading("Profil Segmen", "Kenali kebiasaan belanja setiap kelompok dan pilih strategi yang sesuai.")
    key = ss.algorithm
    with st.container(border=True, key="summary"):
        with st.container(horizontal=True, vertical_alignment="center", key="profilebar"):
            st.html(f'<div class="line-title"><h3>Karakteristik RFM</h3>{badge(key)}</div>')
            with st.container(width=170):
                choose_algorithm("modelProfile")
            mode = st.segmented_control("Statistik", ["Median", "Rata-rata"], default="Median",
                                        label_visibility="collapsed")
        stat = "mean" if mode == "Rata-rata" else "median"
        rows = ""
        for label, seg in segments[key].items():
            r, f, m = seg[stat]
            rows += f"""<tr><td>{dot(label)}<b>{cluster(label)}</b></td><td>{seg['name']}</td>
                <td>{num(seg['n'])}</td><td>{pct(seg['n'],n)}</td><td>{num(r,1)}</td>
                <td>{num(f,1)}</td><td>£{num(m,2)}</td></tr>"""
        st.html(f"""<div class="scroll"><table><thead><tr><th>Cluster</th><th>Profil</th><th>Pelanggan</th>
           <th>Proporsi</th><th>Recency (hari)</th><th>Frequency (kali)</th><th>Monetary</th></tr></thead>
           <tbody>{rows}</tbody></table></div>""")
        st.html(f'<div class="hint">{icon("info",16)} Semakin kecil Recency, semakin dekat waktu belanja terakhir dengan tanggal acuan. '
                'Pilihan statistik hanya mengubah angka di tabel.</div>')
    st.html('<h3 class="section">Strategi per segmen</h3>')
    cards = ""
    for label, seg in segments[key].items():
        r, f, m = seg["median"]
        cards += f"""<article class="card strategy"><div class="line-title"><h4>{dot(label)}{seg['name']}</h4>
          <span class="tag soft">{cluster(label)}</span></div>
          <p>Median · {num(r,1)} hari sejak belanja terakhir, {num(f,1)} transaksi, £{num(m,2)} total belanja.</p>
          <div class="action">{icon("bulb",19)}<span>{seg['action']}</span></div></article>"""
    st.html(f'<div class="strategies">{cards}</div>')
    with st.expander("Bagaimana nama segmen ditentukan?"):
        if key == "dbscan":
            st.write("Nama segmen DBSCAN mengikuti median RFM tiap cluster dibandingkan dengan seluruh pelanggan. "
                     "Noise (−1) menunjukkan pola di luar kepadatan utama. Periksa riwayat belanja sebelum "
                     "menyimpulkan pelanggan tersebut VIP atau grosir.")
        else:
            st.write("Sesuai notebook, cluster dengan rata-rata Monetary tertinggi setelah log1p dan "
                     "standardisasi diberi nama ‘Aktif / nilai tinggi’. Cluster lainnya diberi nama "
                     "‘Kurang aktif / nilai rendah’. Tabel menampilkan RFM dalam satuan asli.")
        st.write("Nomor cluster hanya berlaku di dalam masing-masing model.")


def preset(values):
    ss.sample = values
    ss.submitted = False
    ss.days, ss.orders, ss.amount = values


def simulator():
    heading("Simulasi Pelanggan", "Masukkan satu profil belanja untuk membandingkan hasil ketiga algoritma.")
    with st.container(border=True, key="formbox"):
        with st.container(key="examples", horizontal=True, vertical_alignment="center"):
            st.html("<h3>Data pelanggan</h3>")
            for title, values in [("Aktif", (10,12,4500.0)), ("Lama absen", (300,1,100.0)),
                                  ("Belanja besar", (10,12,50000.0))]:
                st.button(title, key="sample"+str(values[2]), on_click=preset, args=(values,))
        if "days" not in ss:
            ss.days, ss.orders, ss.amount = ss.sample
        with st.form("input", border=False):
            a, b, c = st.columns(3)
            days = a.number_input("Recency · hari sejak belanja terakhir", min_value=0, step=1, key="days")
            orders = b.number_input("Frequency · jumlah transaksi", min_value=1, step=1, key="orders")
            money = c.number_input("Monetary · total belanja (£)", min_value=.01, step=100.0, format="%.2f", key="amount")
            if st.form_submit_button("Cek Segmen Pelanggan", type="primary", icon=":material/search:"):
                ss.sample = (days, orders, money)
                ss.submitted = True
    r, f, m = ss.sample
    st.html(f"""<div class="result-head"><h3>{"Hasil simulasi" if ss.submitted else "Contoh hasil"}</h3>
       <span>{num(r)} hari · {num(f)} transaksi · £{num(m,2)}</span></div>""")
    if any(val < raw[col].min() or val > raw[col].max() for col, val in zip(FEATURES, ss.sample)):
        st.warning("Sebagian input di luar rentang data latih. Tafsirkan hasil dengan hati-hati.")
    outcome = simulate(ss.sample, scaled, scaler, models)
    cards = ""
    for key in outcome:
        label, dist = outcome[key]
        seg = segments[key][label]
        if key == "dbscan":
            reason = (f"Jarak ke titik inti {num(dist,4)} {'>' if label == -1 else '≤'} ε {num(models[key].eps,3)}."
                      if np.isfinite(dist) else "Model tidak memiliki titik inti.")
        elif key == "kmeans":
            reason = f"Jarak ke centroid terdekat {num(dist,4)}."
        else:
            reason = f"Jarak ke pelanggan terdekat {num(dist,4)}."
        cards += f"""<article class="card prediction"><div class="line-title"><h4>{NAMES[key]}</h4>{badge(key)}</div>
              <div class="cl">{dot(label)}{cluster(label)}</div><h3>{seg['name']}</h3>
              <p>{"Prediksi" if key == "kmeans" else "Estimasi"} · {reason}</p>
              <div class="action">{icon('bulb',19)}<span>{seg['action']}</span></div></article>"""
    st.html(f'<div class="predictions">{cards}</div>')
    with st.expander("Cara kerja simulasi dan keterbatasan"):
        st.markdown("""
Ketiga fitur diproses dalam urutan **Recency, Frequency, Monetary** memakai
`np.log1p` lalu `scaler.transform` yang sama seperti saat latihan.

- **K-Means** memakai `predict` untuk memilih centroid terdekat.
- **Agglomerative** memakai label satu pelanggan latih terdekat dalam jarak Euclidean.
- **DBSCAN** memakai label titik inti terdekat jika jaraknya ≤ ε. Jika lebih jauh, labelnya −1 (noise).
  Titik tepi dan noise tidak menjadi rujukan.

Dua metode terakhir adalah pendekatan untuk data baru. Pelatihan ulang dengan data tambahan dapat mengubah
cluster. Jarak bukan probabilitas. Noise tidak otomatis berarti VIP atau pelanggan grosir.
""")
        st.dataframe(raw.agg(["min","max"]).rename(index={"min":"Minimum latih", "max":"Maksimum latih"}))


nav()
{"ringkasan": overview, "profil": detail, "simulasi": simulator}[ss.page]()
with st.container(key="footer", horizontal=True, vertical_alignment="center"):
    st.html('<div class="foot">Online Retail · UCI Machine Learning Repository · CC BY 4.0</div>')

from flask import Flask, render_template, request
from ultralytics import YOLO
import cv2
import os
import uuid
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# load model
model = YOLO("best.pt")

DATA_PENYAKIT = {
    "leaf-blight": {
        "nama": "Hawar Daun Jagung (Leaf Blight)",
        "gambar": "images/hawar.jpg",
        "deskripsi": (
            "Hawar daun jagung merupakan penyakit yang disebabkan oleh jamur patogen "
            "yang menyerang bagian daun tanaman jagung. Penyakit ini ditandai dengan "
            "munculnya bercak coklat memanjang yang dapat berkembang menjadi lebih luas. "
            "Serangan hawar daun menyebabkan terganggunya proses fotosintesis sehingga "
            "pertumbuhan tanaman menjadi terhambat. Jika tidak ditangani dengan baik, "
            "penyakit ini dapat menyebabkan penurunan hasil panen secara signifikan, "
            "bahkan berpotensi menyebabkan gagal panen pada kondisi serangan berat."
        ),
        "ciri": [
            "Bercak coklat memanjang pada daun",
            "Ujung daun mengering dan mati",
            "Pertumbuhan tanaman melambat",
            "Hasil panen menurun"
        ],
        "solusi": [
            "Buang dan musnahkan daun yang terinfeksi",
            "Gunakan fungisida sesuai dosis anjuran",
            "Atur jarak tanam agar sirkulasi udara baik",
            "Lakukan rotasi tanaman"
        ]
    },

    "common-rust": {
        "nama": "Karat Daun Jagung (Common Rust)",
        "gambar": "images/karat.jpg",
        "deskripsi": (
            "Karat daun jagung merupakan penyakit yang disebabkan oleh jamur Puccinia sorghi. "
            "Penyakit ini ditandai dengan munculnya bintik-bintik kecil berwarna oranye "
            "hingga coklat pada permukaan daun. Dalam kondisi lembap dan suhu yang sesuai, "
            "penyakit ini dapat menyebar dengan cepat. Karat daun dapat mengurangi "
            "kemampuan fotosintesis tanaman sehingga mengganggu pertumbuhan dan produksi."
        ),
        "ciri": [
            "Bintik oranye atau coklat pada daun",
            "Daun menguning",
            "Fotosintesis terganggu"
        ],
        "solusi": [
            "Gunakan varietas jagung tahan penyakit",
            "Semprot fungisida sistemik",
            "Pantau tanaman secara rutin"
        ]
    },

    "gray-leaf-spot": {
        "nama": "Bercak Daun Abu-abu (Gray Leaf Spot)",
        "gambar": "images/bercak.jpg",
        "deskripsi": (
            "Bercak daun abu-abu merupakan penyakit yang disebabkan oleh jamur Cercospora "
            "zeae-maydis. Penyakit ini menyebabkan munculnya bercak memanjang berwarna "
            "abu-abu pada daun jagung. Seiring waktu, bercak dapat meluas dan menyebabkan "
            "daun mengering. Penyakit ini sangat berbahaya karena dapat mengurangi luas "
            "daun hijau yang berfungsi dalam fotosintesis."
        ),
        "ciri": [
            "Bercak abu-abu memanjang",
            "Daun menjadi kering",
            "Pertumbuhan tanaman terhambat"
        ],
        "solusi": [
            "Lakukan rotasi tanaman",
            "Kurangi kelembapan lahan",
            "Gunakan fungisida sesuai anjuran"
        ]
    }
}

SOLUSI = {
    "Hawar": [
        "Buang dan musnahkan daun jagung yang terinfeksi untuk mencegah penyebaran penyakit.",
        "Gunakan fungisida berbahan aktif mankozeb atau propineb sesuai dosis anjuran.",
        "Lakukan rotasi tanaman untuk memutus siklus penyakit.",
        "Atur jarak tanam agar sirkulasi udara lebih baik."
    ],

    "Karat": [
        "Gunakan varietas jagung yang tahan terhadap penyakit karat daun.",
        "Semprotkan fungisida sistemik seperti tebukonazol atau azoksistrobin jika serangan meluas.",
        "Hindari penanaman jagung dengan jarak terlalu rapat.",
        "Lakukan pemantauan rutin pada daun jagung."
    ],

    "Bercak": [
        "Lakukan rotasi tanaman dan bersihkan sisa tanaman yang terinfeksi.",
        "Gunakan fungisida berbahan aktif klorotalonil atau strobilurin.",
        "Kurangi kelembapan berlebih di area tanam.",
        "Tingkatkan sirkulasi udara dengan pengaturan jarak tanam."
    ],

    "Sehat": [
        "Lakukan pemupukan seimbang sesuai kebutuhan tanaman.",
        "Pastikan penyiraman dilakukan secara cukup dan teratur.",
        "Lakukan pengendalian hama dan penyakit secara berkala.",
        "Pertahankan kebersihan lahan pertanian."
    ]
}


@app.route("/disease/<slug>")
def detail_penyakit(slug):
    data = DATA_PENYAKIT.get(slug)
    if not data:
        return "Penyakit tidak ditemukan", 404

    return render_template(
        "disease.html",
        nama=data["nama"],
        data=data
    )

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/detect", methods=["GET", "POST"])
def detect():
    if request.method == "POST":
        file = request.files["image"]
        filename = f"{uuid.uuid4()}.jpg"
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(image_path)

        # YOLO detection
        results = model(image_path)
        result_img = results[0].plot()

        result_path = os.path.join(RESULT_FOLDER, filename)
        cv2.imwrite(result_path, result_img)
        result_filename = f"results/{filename}"

        boxes = results[0].boxes
        if boxes:
            confidences = boxes.conf.cpu().numpy()
            avg_conf = float(np.mean(confidences)) * 100
            class_id = int(boxes.cls[0])
            label = model.names[class_id]
            solusi = SOLUSI.get(label, ["Solusi belum tersedia."])
        else:
            avg_conf = 0
            label = "Tidak terdeteksi"
            solusi = ["Tidak ditemukan penyakit pada daun jagung."]

        return render_template(
            "detect.html",
            result_image=result_filename,
            confidence=round(avg_conf, 2),
            label=label,
            solusi=solusi
        )

    return render_template("detect.html")

if __name__ == "__main__":
    app.run(debug=True)

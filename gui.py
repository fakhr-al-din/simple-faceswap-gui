import cv2
import insightface
from insightface.app import FaceAnalysis
from image_enhancer import enhance_img

face_analysis = FaceAnalysis(name='buffalo_l')
face_analysis.prepare(ctx_id=0, det_size=(640, 640))

swapper = insightface.model_zoo.get_model('models/inswapper_128.onnx',
                                          download=False,
                                          download_zip=False)

import sys
from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QCheckBox, QLabel, QScrollArea, QFileDialog
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtCore import Qt


class FaceSwapGUI(QWidget):
    def __init__(self, screen_size):
        super().__init__()

        self.target_image = None
        self.target_face = None
        self.source_face = None
        self.face_list = []
        self.result = None

        w = screen_size.width()
        h = screen_size.height()
        app_w = 1000
        app_h = 900
        pos_w = int((w // 2) - (app_w // 2))
        pos_h = int((h // 2) - (app_h // 2))
        self.setWindowTitle("FaceSwap")
        self.setGeometry(pos_w, pos_h, app_w, app_h)
        self.setFixedSize(app_w, app_h)

        main_lyt = QVBoxLayout(self)

        self.image_viewer = QLabel(self)
        self.image_viewer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_viewer.setFixedSize(1000, 600)

        # Buttons under image viewer
        self.btn_under_img_wgt = QWidget()
        self.btn_under_img_lyt = QHBoxLayout()

        self.sel_target_btn = QPushButton("Select target image", self)
        self.sel_target_btn.clicked.connect(self.select_target_image)

        self.search_btn = QPushButton("Search faces", self)
        self.search_btn.clicked.connect(self.search_faces)

        self.btn_under_img_lyt.addWidget(self.sel_target_btn)
        self.btn_under_img_lyt.addWidget(self.search_btn)

        self.btn_under_img_wgt.setLayout(self.btn_under_img_lyt)
        self.btn_under_img_wgt.setFixedHeight(50)

        # Горизонтальный скролл для маленьких картинок
        self.src_faces = QScrollArea(self)
        self.src_faces.setWidgetResizable(True)

        self.src_faces_lyt = QHBoxLayout()

        self.src_faces_wgt = QWidget()
        self.src_faces_wgt.setLayout(self.src_faces_lyt)

        self.src_faces.setWidget(self.src_faces_wgt)
        self.src_faces.setFixedHeight(120)

        # Галочка "enhance"
        self.enhance_chkbx = QCheckBox("Enhance", self)

        # Select target image

        self.btn_under_src_wgt = QWidget()
        self.btn_under_src_lyt = QHBoxLayout()

        self.sel_face_btn = QPushButton("Select new face", self)
        self.sel_face_btn.clicked.connect(self.select_new_face_image)

        self.swap_btn = QPushButton("Swap", self)
        self.swap_btn.clicked.connect(self.swap_faces)

        self.save_btn = QPushButton("Save result", self)
        self.save_btn.clicked.connect(self.save_image)

        self.btn_under_src_lyt.addWidget(self.sel_face_btn)
        self.btn_under_src_lyt.addWidget(self.swap_btn)
        self.btn_under_src_lyt.addWidget(self.save_btn)

        self.btn_under_src_wgt.setLayout(self.btn_under_src_lyt)
        self.btn_under_src_wgt.setFixedHeight(50)

        # Добавление виджетов в основной лэйаут
        main_lyt.addWidget(self.image_viewer)
        main_lyt.addWidget(self.btn_under_img_wgt)
        main_lyt.addWidget(self.src_faces)
        main_lyt.addWidget(self.enhance_chkbx)
        main_lyt.addWidget(self.btn_under_src_wgt)

        self.setLayout(main_lyt)

    def select_target_image(self):
        file_dialog = QFileDialog(self)
        file_dialog.setWindowTitle("Select target image")
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        file_dialog.setViewMode(QFileDialog.ViewMode.Detail)

        if file_dialog.exec():
            filename = file_dialog.selectedFiles()[0]
            self.target_image = cv2.imread(filename)
            h, w, c = self.target_image.shape
            bytes_per_line = w * c
            qImg = QImage(self.target_image.data.tobytes(), w, h, bytes_per_line, QImage.Format.Format_BGR888)
            self.image_viewer.setPixmap(QPixmap.fromImage(qImg).scaled(1000, 600, Qt.AspectRatioMode.KeepAspectRatio))
    
    def select_new_face_image(self):
        file_dialog = QFileDialog(self)
        file_dialog.setWindowTitle("Select source face")
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        file_dialog.setViewMode(QFileDialog.ViewMode.Detail)

        if file_dialog.exec():
            filename = file_dialog.selectedFiles()[0]
            source = cv2.imread(filename)
            self.source_face = face_analysis.get(source)[0]

    def cut_bbox(self, image, bbox):
        image = image.copy()
        x1, y1, x2, y2 = bbox.astype(int).clip(min=0).tolist()
        face_crop = image[y1:y2, x1:x2, :]
        return face_crop

    def search_faces(self):
        if self.target_image is None:
            return
        # clean faces
        while self.src_faces_lyt.count():
            child = self.src_faces_lyt.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        
        self.face_list = face_analysis.get(self.target_image)
        for i, face in enumerate(self.face_list):
            face_crop = self.cut_bbox(self.target_image, face.bbox)
            h, w, c = face_crop.shape
            bytes_per_line = w * c
            qImg = QImage(face_crop.data.tobytes(), w, h, bytes_per_line, QImage.Format.Format_BGR888)
            small_image_label = QLabel(self)
            small_image_label.setPixmap(QPixmap.fromImage(qImg).scaled(100, 100, Qt.AspectRatioMode.KeepAspectRatio))
            small_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            small_image_label.mousePressEvent = lambda event, x=i: self.select_target_face(x)
            self.src_faces_lyt.addWidget(small_image_label)

    def select_target_face(self, i):
        # clean styles
        for j in range(self.src_faces_lyt.count()):
            self.src_faces_lyt.itemAt(j).widget().setStyleSheet("")

        highlighted = self.src_faces_lyt.itemAt(i).widget()
        highlighted.setStyleSheet("border: 1px solid red")
        self.target_face = self.face_list[i]

    def swap_faces(self):
        if self.target_image is None or self.target_face is None or self.source_face is None:
            return
        self.result = swapper.get(self.target_image, self.target_face, self.source_face, paste_back=True)
        if self.enhance_chkbx.isChecked():
            self.result = enhance_img(self.result, self.target_face.bbox)
        h, w, c = self.result.shape
        bytes_per_line = w * c
        qImg = QImage(self.result.data.tobytes(), w, h, bytes_per_line, QImage.Format.Format_BGR888)
        self.image_viewer.setPixmap(QPixmap.fromImage(qImg).scaled(1000, 600, Qt.AspectRatioMode.KeepAspectRatio))

    def save_image(self):
        if self.result is None:
            return
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.FileMode.AnyFile)
        file_dialog.setViewMode(QFileDialog.ViewMode.Detail)
        filename = file_dialog.getSaveFileName(self, "Save as")[0]
        cv2.imwrite(filename, self.result)

    

if __name__ == '__main__':
    app = QApplication(sys.argv)
    screen_size = app.primaryScreen().size()
    window = FaceSwapGUI(screen_size)
    window.show()
    sys.exit(app.exec())

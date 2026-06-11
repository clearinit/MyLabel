#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频标注工具 v1.2
修复滚轮缩放问题
"""

import sys
import os
import cv2
import json
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QFileDialog,
    QMessageBox, QProgressBar, QGroupBox, QSpinBox,
    QListWidget, QListWidgetItem,
    QGraphicsView, QGraphicsScene, QGraphicsRectItem, QGraphicsPixmapItem,
    QGraphicsItem, QShortcut, QInputDialog, QCheckBox
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QRectF, QPointF, QSize
)
from PyQt5.QtGui import (
    QPixmap, QPen, QColor, QKeySequence, QPainter,
    QFont, QWheelEvent, QBrush, QTransform
)


# ==================== 视频导出线程 ====================

class VideoExportThread(QThread):
    progress = pyqtSignal(int)
    frame_saved = pyqtSignal(str)
    finished_export = pyqtSignal(int, str)
    error = pyqtSignal(str)
    log = pyqtSignal(str)

    def __init__(self, video_path, output_dir, img_format='jpg',
                 frame_interval=1, resize=None):
        super().__init__()
        self.video_path = video_path
        self.output_dir = output_dir
        self.img_format = img_format.lower()
        self.frame_interval = max(1, frame_interval)
        self.resize = resize
        self.video_name = Path(video_path).stem

    def run(self):
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.error.emit(f"无法打开视频: {self.video_path}")
                return

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            self.log.emit(f"视频: {w}x{h}, {fps:.1f}fps, 共{total_frames}帧")
            os.makedirs(self.output_dir, exist_ok=True)

            frame_idx = 0
            saved_count = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % self.frame_interval == 0:
                    if self.resize:
                        frame = cv2.resize(frame, self.resize)

                    filename = f"{self.video_name}_{frame_idx:06d}.{self.img_format}"
                    filepath = os.path.join(self.output_dir, filename)

                    if self.img_format == 'png':
                        success = cv2.imwrite(filepath, frame)
                    else:
                        success = cv2.imwrite(filepath, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                    if success:
                        saved_count += 1
                        self.frame_saved.emit(filepath)

                frame_idx += 1
                progress = int((frame_idx / total_frames) * 100) if total_frames > 0 else 0
                self.progress.emit(progress)

            cap.release()
            self.finished_export.emit(saved_count, self.output_dir)

        except Exception as e:
            self.error.emit(str(e))


# ==================== 简化矩形项 ====================

class SimpleRectItem(QGraphicsRectItem):
    def __init__(self, rect, class_id=0, class_name="UAV", color=None, parent=None):
        super().__init__(rect, parent)
        self.class_id = class_id
        self.class_name = class_name

        if color is None:
            color = QColor(0, 255, 0)
        self._color = color

        self.setPen(QPen(self._color, 2, Qt.SolidLine))
        self.setBrush(QColor(self._color.red(), self._color.green(),
                             self._color.blue(), 40))
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setAcceptHoverEvents(True)

    def hoverEnterEvent(self, event):
        self.setPen(QPen(QColor(255, 255, 0), 3, Qt.SolidLine))
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.setPen(QPen(self._color, 2, Qt.SolidLine))
        super().hoverLeaveEvent(event)

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        rect = self.rect()
        font = QFont("Microsoft YaHei", 10, QFont.Bold)
        painter.setFont(font)

        text = f"{self.class_name}"
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(text) + 10
        text_h = metrics.height() + 4

        text_rect = QRectF(rect.left(), rect.top() - text_h, text_w, text_h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(self._color))
        painter.drawRect(text_rect)

        painter.setPen(QPen(Qt.white, 1))
        painter.drawText(text_rect, Qt.AlignCenter, text)

    def to_pixels(self, img_w, img_h):
        r = self.rect()
        return r.x(), r.y(), r.width(), r.height()

    def to_yolo_norm(self, img_w, img_h):
        r = self.rect()
        x = (r.x() + r.width() / 2) / img_w
        y = (r.y() + r.height() / 2) / img_h
        w = r.width() / img_w
        h = r.height() / img_h
        x = max(0.0, min(1.0, x))
        y = max(0.0, min(1.0, y))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        return f"{self.class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"

    def to_yolo_pixel(self, img_w, img_h):
        r = self.rect()
        x = r.x() + r.width() / 2
        y = r.y() + r.height() / 2
        w = r.width()
        h = r.height()
        return f"{self.class_id} {x:.2f} {y:.2f} {w:.2f} {h:.2f}"


# ==================== 标注场景 ====================

class AnnotationScene(QGraphicsScene):
    rect_created = pyqtSignal(object)
    rect_deleted = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._drawing = False
        self._start_point = None
        self._temp_rect = None
        self._current_class_id = 0
        self._current_class_name = "UAV"
        self._class_colors = [
            QColor(0, 255, 0), QColor(255, 0, 0), QColor(0, 0, 255),
            QColor(255, 255, 0), QColor(255, 0, 255), QColor(0, 255, 255),
            QColor(255, 128, 0), QColor(128, 0, 255),
        ]
        self._pixmap_item = None
        self._img_w = 0
        self._img_h = 0

    def set_class(self, class_id, class_name):
        self._current_class_id = class_id
        self._current_class_name = class_name

    def set_image(self, pixmap):
        self.clear()
        self._pixmap_item = QGraphicsPixmapItem(pixmap)
        self._pixmap_item.setAcceptedMouseButtons(Qt.NoButton)
        self.addItem(self._pixmap_item)
        self._img_w = pixmap.width()
        self._img_h = pixmap.height()
        self.setSceneRect(0, 0, self._img_w, self._img_h)

    def get_image_size(self):
        return self._img_w, self._img_h

    def _get_rect_at(self, pos):
        for item in self.items(pos):
            if isinstance(item, SimpleRectItem):
                return item
        return None

    def mousePressEvent(self, event):
        self.setFocus(Qt.MouseFocusReason)

        if event.button() == Qt.LeftButton:
            clicked_item = self._get_rect_at(event.scenePos())
            if clicked_item is None:
                self._drawing = True
                self._start_point = event.scenePos()
                rect = QRectF(self._start_point, self._start_point)
                color = self._class_colors[self._current_class_id % len(self._class_colors)]
                self._temp_rect = SimpleRectItem(rect, self._current_class_id,
                                                 self._current_class_name, color)
                self.addItem(self._temp_rect)

        elif event.button() == Qt.RightButton:
            clicked_item = self._get_rect_at(event.scenePos())
            if clicked_item and isinstance(clicked_item, SimpleRectItem):
                self.removeItem(clicked_item)
                self.rect_deleted.emit(clicked_item)
                del clicked_item

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drawing and self._temp_rect:
            rect = QRectF(self._start_point, event.scenePos()).normalized()
            rect.setLeft(max(0, rect.left()))
            rect.setTop(max(0, rect.top()))
            rect.setRight(min(self._img_w, rect.right()))
            rect.setBottom(min(self._img_h, rect.bottom()))
            self._temp_rect.setRect(rect)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drawing:
            self._drawing = False
            if self._temp_rect:
                rect = self._temp_rect.rect()
                if rect.width() > 3 and rect.height() > 3:
                    self.rect_created.emit(self._temp_rect)
                else:
                    self.removeItem(self._temp_rect)
                    del self._temp_rect
                self._temp_rect = None
        super().mouseReleaseEvent(event)

    def get_all_items(self):
        return [item for item in self.items() if isinstance(item, SimpleRectItem)]

    def get_all_annotations(self):
        return [item.to_yolo_norm(self._img_w, self._img_h)
                for item in self.get_all_items()]

    def load_annotations(self, annotations, img_w, img_h):
        self._img_w = img_w
        self._img_h = img_h
        for ann in annotations:
            parts = ann.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            x, y, w, h = map(float, parts[1:])
            px = (x - w / 2) * img_w
            py = (y - h / 2) * img_h
            pw = w * img_w
            ph = h * img_h
            rect = QRectF(px, py, pw, ph)
            color = self._class_colors[class_id % len(self._class_colors)]
            item = SimpleRectItem(rect, class_id, f"Class_{class_id}", color)
            self.addItem(item)

    def delete_all_rects(self):
        for item in list(self.items()):
            if isinstance(item, SimpleRectItem):
                self.removeItem(item)
                del item


# ==================== 修复后的视图 ====================

class AnnotationView(QGraphicsView):
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)

        # 缩放状态
        self._scale = 1.0
        self._min_scale = 0.1
        self._max_scale = 10.0
        self._scale_step = 1.15

    def wheelEvent(self, event: QWheelEvent):
        """基于当前变换矩阵的缩放"""
        delta = event.angleDelta().y()

        if delta > 0:
            factor = self._scale_step
        else:
            factor = 1.0 / self._scale_step

        new_scale = self._scale * factor

        # 限制缩放范围
        if new_scale < self._min_scale:
            factor = self._min_scale / self._scale
            new_scale = self._min_scale
        elif new_scale > self._max_scale:
            factor = self._max_scale / self._scale
            new_scale = self._max_scale

        self._scale = new_scale
        self.scale(factor, factor)
        event.accept()

    def reset_zoom(self):
        """重置为原始大小"""
        self.resetTransform()
        self._scale = 1.0

    def fit_to_view(self):
        """自适应视图并记录缩放基准"""
        self.resetTransform()
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        # 计算当前实际缩放比例
        transform = self.transform()
        self._scale = transform.m11()  # 水平缩放因子


# ==================== 主窗口 ====================

class VideoAnnotationTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频标注工具 v1.2 | 左键标注 | 右键删除 | 多格式输出")
        self.setGeometry(100, 100, 1400, 900)

        self.current_image_dir = ""
        self.current_label_dir = ""
        self.current_image_list = []
        self.current_idx = -1
        self.class_list = [("UAV", 0)]

        self.init_ui()
        self.init_shortcuts()

    def init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        left_panel = self._create_left_panel()
        main_layout.addWidget(left_panel, 0)

        center_panel = self._create_center_panel()
        main_layout.addWidget(center_panel, 1)

        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, 0)

        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪")

    def _create_left_panel(self):
        panel = QWidget()
        panel.setMaximumWidth(320)
        layout = QVBoxLayout(panel)

        # 视频导出
        export_group = QGroupBox("📹 视频帧导出")
        export_layout = QVBoxLayout(export_group)

        video_h = QHBoxLayout()
        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText("选择视频文件...")
        btn_browse_video = QPushButton("浏览")
        btn_browse_video.clicked.connect(self.browse_video)
        video_h.addWidget(self.video_path_edit)
        video_h.addWidget(btn_browse_video)
        export_layout.addLayout(video_h)

        out_h = QHBoxLayout()
        self.export_out_edit = QLineEdit()
        self.export_out_edit.setPlaceholderText("输出目录...")
        btn_browse_out = QPushButton("浏览")
        btn_browse_out.clicked.connect(self.browse_export_dir)
        out_h.addWidget(self.export_out_edit)
        out_h.addWidget(btn_browse_out)
        export_layout.addLayout(out_h)

        fmt_h = QHBoxLayout()
        fmt_h.addWidget(QLabel("格式:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["jpg", "png"])
        fmt_h.addWidget(self.fmt_combo)

        fmt_h.addWidget(QLabel("间隔:"))
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 100)
        self.interval_spin.setValue(1)
        fmt_h.addWidget(self.interval_spin)
        export_layout.addLayout(fmt_h)

        self.btn_export = QPushButton("▶ 开始导出帧")
        self.btn_export.setStyleSheet("background-color: #4CAF50; color: white; padding: 8px;")
        self.btn_export.clicked.connect(self.start_export)
        export_layout.addWidget(self.btn_export)

        self.export_progress = QProgressBar()
        self.export_progress.setVisible(False)
        export_layout.addWidget(self.export_progress)

        self.export_log = QLabel("")
        self.export_log.setStyleSheet("color: #666; font-size: 11px;")
        self.export_log.setWordWrap(True)
        export_layout.addWidget(self.export_log)

        layout.addWidget(export_group)

        # 数据集加载
        dataset_group = QGroupBox("📁 数据集加载")
        ds_layout = QVBoxLayout(dataset_group)

        img_h = QHBoxLayout()
        self.img_dir_edit = QLineEdit()
        self.img_dir_edit.setPlaceholderText("图像文件夹...")
        btn_img_dir = QPushButton("浏览")
        btn_img_dir.clicked.connect(self.browse_image_dir)
        img_h.addWidget(self.img_dir_edit)
        img_h.addWidget(btn_img_dir)
        ds_layout.addLayout(img_h)

        lbl_h = QHBoxLayout()
        self.lbl_dir_edit = QLineEdit()
        self.lbl_dir_edit.setPlaceholderText("标签根目录...")
        btn_lbl_dir = QPushButton("浏览")
        btn_lbl_dir.clicked.connect(self.browse_label_dir)
        lbl_h.addWidget(self.lbl_dir_edit)
        lbl_h.addWidget(btn_lbl_dir)
        ds_layout.addLayout(lbl_h)

        btn_load = QPushButton("📂 加载图像列表")
        btn_load.clicked.connect(self.load_image_list)
        ds_layout.addWidget(btn_load)

        layout.addWidget(dataset_group)

        # 标注控制
        anno_group = QGroupBox("✏️ 标注控制")
        anno_layout = QVBoxLayout(anno_group)

        class_h = QHBoxLayout()
        class_h.addWidget(QLabel("当前类别:"))
        self.class_combo = QComboBox()
        self.class_combo.addItem("UAV (0)")
        self.class_combo.currentIndexChanged.connect(self.on_class_changed)
        class_h.addWidget(self.class_combo)
        anno_layout.addLayout(class_h)

        btn_add_class = QPushButton("➕ 添加类别")
        btn_add_class.clicked.connect(self.add_class)
        anno_layout.addWidget(btn_add_class)

        # 输出格式选择
        format_group = QGroupBox("📤 输出格式（可多选）")
        format_layout = QVBoxLayout(format_group)

        self.chk_yolo_norm = QCheckBox("YOLO归一化 (.txt) — class x y w h [0~1]")
        self.chk_yolo_norm.setChecked(True)
        format_layout.addWidget(self.chk_yolo_norm)

        self.chk_yolo_pixel = QCheckBox("YOLO像素 (.txt) — class x y w h (像素值)")
        format_layout.addWidget(self.chk_yolo_pixel)

        self.chk_voc = QCheckBox("VOC XML (.xml) — Pascal VOC格式")
        format_layout.addWidget(self.chk_voc)

        self.chk_csv = QCheckBox("CSV (.csv) — 每行一个框")
        format_layout.addWidget(self.chk_csv)

        anno_layout.addWidget(format_group)

        btn_clear = QPushButton("🗑️ 清空当前标注")
        btn_clear.setStyleSheet("color: #c00;")
        btn_clear.clicked.connect(self.clear_current_annotations)
        anno_layout.addWidget(btn_clear)

        tip = QLabel(
            "操作说明:\n"
            "• 左键拖拽: 绘制矩形框\n"
            "• 右键点击框: 删除该框\n"
            "• 滚轮: 缩放视图\n"
            "• F: 自适应 | R: 重置缩放\n"
            "• A/D: 上一张/下一张"
        )
        tip.setStyleSheet("color: #666; font-size: 12px;")
        tip.setWordWrap(True)
        anno_layout.addWidget(tip)

        btn_save = QPushButton("💾 保存标注 (Ctrl+S)")
        btn_save.setStyleSheet("background-color: #2196F3; color: white; padding: 8px;")
        btn_save.clicked.connect(self.save_current_annotation)
        anno_layout.addWidget(btn_save)

        layout.addWidget(anno_group)

        nav_group = QGroupBox("🧭 图像导航")
        nav_layout = QHBoxLayout(nav_group)

        self.btn_prev = QPushButton("◀ 上一张 (A)")
        self.btn_prev.clicked.connect(self.prev_image)
        nav_layout.addWidget(self.btn_prev)

        self.btn_next = QPushButton("下一张 (D) ▶")
        self.btn_next.clicked.connect(self.next_image)
        nav_layout.addWidget(self.btn_next)

        layout.addWidget(nav_group)

        self.info_label = QLabel("未加载图像")
        self.info_label.setStyleSheet("color: #333; font-weight: bold;")
        layout.addWidget(self.info_label)

        layout.addStretch()
        return panel

    def _create_center_panel(self):
        self.scene = AnnotationScene()
        self.view = AnnotationView(self.scene)
        self.scene.rect_created.connect(self.on_rect_created)
        self.scene.rect_deleted.connect(self.on_rect_deleted)
        return self.view

    def _create_right_panel(self):
        panel = QWidget()
        panel.setMaximumWidth(250)
        layout = QVBoxLayout(panel)

        layout.addWidget(QLabel("📋 图像列表"))

        self.list_widget = QListWidget()
        self.list_widget.itemClicked.connect(self.on_list_item_clicked)
        layout.addWidget(self.list_widget)

        self.stats_label = QLabel("总计: 0 张")
        layout.addWidget(self.stats_label)

        return panel

    def init_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+S"), self, self.save_current_annotation)
        QShortcut(QKeySequence("Right"), self, self.next_image)
        QShortcut(QKeySequence("Left"), self, self.prev_image)
        QShortcut(QKeySequence("A"), self, self.prev_image)
        QShortcut(QKeySequence("D"), self, self.next_image)
        QShortcut(QKeySequence("F"), self, self.view.fit_to_view)
        QShortcut(QKeySequence("R"), self, self.view.reset_zoom)

    def browse_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv);;所有文件 (*)"
        )
        if path:
            self.video_path_edit.setText(path)
            if not self.export_out_edit.text():
                self.export_out_edit.setText(os.path.join(
                    os.path.dirname(path), "exported_frames"
                ))

    def browse_export_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.export_out_edit.setText(path)

    def browse_image_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if path:
            self.img_dir_edit.setText(path)
            # 自动设置标签目录
            if not self.lbl_dir_edit.text():
                self.lbl_dir_edit.setText(os.path.join(
                    os.path.dirname(path), "labels"
                ))
            # 【关键】选择后自动加载，无需再点按钮
            self.load_image_list()

    def browse_label_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择标签根目录")
        if path:
            self.lbl_dir_edit.setText(path)
            # 如果图像目录已选，也自动刷新
            if self.img_dir_edit.text() and os.path.exists(self.img_dir_edit.text()):
                self.load_image_list()

    def start_export(self):
        video_path = self.video_path_edit.text()
        output_dir = self.export_out_edit.text()

        if not video_path or not os.path.exists(video_path):
            QMessageBox.warning(self, "错误", "请选择有效的视频文件")
            return
        if not output_dir:
            QMessageBox.warning(self, "错误", "请选择输出目录")
            return

        self.export_progress.setVisible(True)
        self.export_progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.export_log.setText("开始导出...")

        self.export_thread = VideoExportThread(
            video_path, output_dir,
            self.fmt_combo.currentText(),
            self.interval_spin.value()
        )
        self.export_thread.progress.connect(self.export_progress.setValue)
        self.export_thread.frame_saved.connect(self.on_frame_saved)
        self.export_thread.finished_export.connect(self.on_export_finished)
        self.export_thread.error.connect(self.on_export_error)
        self.export_thread.log.connect(self.on_export_log)
        self.export_thread.start()

    def on_frame_saved(self, path):
        self.status_bar.showMessage(f"已保存: {os.path.basename(path)}")

    def on_export_finished(self, count, out_dir):
        self.export_progress.setVisible(False)
        self.btn_export.setEnabled(True)
        self.export_log.setText(f"导出完成: {count} 帧")
        QMessageBox.information(self, "导出完成", f"成功导出 {count} 帧")
        self.img_dir_edit.setText(out_dir)
        self.load_image_list()

    def on_export_error(self, msg):
        self.export_progress.setVisible(False)
        self.btn_export.setEnabled(True)
        self.export_log.setText(f"错误: {msg}")
        QMessageBox.critical(self, "导出错误", msg)

    def on_export_log(self, msg):
        self.export_log.setText(msg)

    def load_image_list(self):
        img_dir = self.img_dir_edit.text()
        if not img_dir or not os.path.exists(img_dir):
            QMessageBox.warning(self, "错误", "请选择有效的图像目录")
            return

        self.current_image_dir = img_dir
        self.current_label_dir = self.lbl_dir_edit.text() or os.path.join(img_dir, "../labels")

        for sub in ["labels_yolo", "labels_yolo_pixel", "labels_voc", "labels_csv"]:
            os.makedirs(os.path.join(self.current_label_dir, sub), exist_ok=True)

        exts = ('.jpg', '.jpeg', '.png', '.bmp')
        self.current_image_list = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith(exts)
        ])

        self.list_widget.clear()
        for img_name in self.current_image_list:
            item = QListWidgetItem(img_name)
            base = img_name.rsplit('.', 1)[0]
            has_label = any(
                os.path.exists(os.path.join(self.current_label_dir, sub, f"{base}.txt"))
                or os.path.exists(os.path.join(self.current_label_dir, sub, f"{base}.xml"))
                or os.path.exists(os.path.join(self.current_label_dir, sub, f"{base}.csv"))
                for sub in ["labels_yolo", "labels_yolo_pixel", "labels_voc", "labels_csv"]
            )
            if has_label:
                item.setForeground(QColor(0, 150, 0))
                item.setToolTip("已标注")
            self.list_widget.addItem(item)

        self.stats_label.setText(f"总计: {len(self.current_image_list)} 张")

        if self.current_image_list:
            self.current_idx = 0
            self.show_image(0)

    def show_image(self, idx):
        if not (0 <= idx < len(self.current_image_list)):
            return

        if self.current_idx >= 0:
            self.save_current_annotation(silent=True)

        self.current_idx = idx
        img_name = self.current_image_list[idx]
        img_path = os.path.join(self.current_image_dir, img_name)

        pixmap = QPixmap(img_path)
        if pixmap.isNull():
            QMessageBox.warning(self, "错误", f"无法加载图像: {img_name}")
            return

        self.scene.set_image(pixmap)

        base_name = img_name.rsplit('.', 1)[0]
        yolo_path = os.path.join(self.current_label_dir, "labels_yolo", f"{base_name}.txt")
        if os.path.exists(yolo_path):
            with open(yolo_path, 'r') as f:
                annotations = f.readlines()
            self.scene.load_annotations(annotations, pixmap.width(), pixmap.height())

        self.list_widget.setCurrentRow(idx)
        self.info_label.setText(
            f"{idx + 1}/{len(self.current_image_list)}\n"
            f"{img_name}\n"
            f"尺寸: {pixmap.width()}x{pixmap.height()}"
        )
        self.status_bar.showMessage(f"当前: {img_name} | 框数: {len(self.scene.get_all_items())}")
        self.view.fit_to_view()

    # ==================== 多格式保存 ====================

    def save_current_annotation(self, silent=False):
        if self.current_idx < 0 or not self.current_image_list:
            return

        img_name = self.current_image_list[self.current_idx]
        base_name = img_name.rsplit('.', 1)[0]
        img_w, img_h = self.scene.get_image_size()
        items = self.scene.get_all_items()

        saved_formats = []

        if self.chk_yolo_norm.isChecked():
            yolo_dir = os.path.join(self.current_label_dir, "labels_yolo")
            os.makedirs(yolo_dir, exist_ok=True)
            yolo_path = os.path.join(yolo_dir, f"{base_name}.txt")
            lines = [item.to_yolo_norm(img_w, img_h) for item in items]
            with open(yolo_path, 'w') as f:
                f.write('\n'.join(lines) + '\n' if lines else '')
            saved_formats.append("YOLO归一化")

        if self.chk_yolo_pixel.isChecked():
            yolo_px_dir = os.path.join(self.current_label_dir, "labels_yolo_pixel")
            os.makedirs(yolo_px_dir, exist_ok=True)
            yolo_px_path = os.path.join(yolo_px_dir, f"{base_name}.txt")
            lines = [item.to_yolo_pixel(img_w, img_h) for item in items]
            with open(yolo_px_path, 'w') as f:
                f.write('\n'.join(lines) + '\n' if lines else '')
            saved_formats.append("YOLO像素")

        if self.chk_voc.isChecked():
            voc_dir = os.path.join(self.current_label_dir, "labels_voc")
            os.makedirs(voc_dir, exist_ok=True)
            voc_path = os.path.join(voc_dir, f"{base_name}.xml")
            self._save_voc_xml(voc_path, img_name, img_w, img_h, items)
            saved_formats.append("VOC")

        if self.chk_csv.isChecked():
            csv_dir = os.path.join(self.current_label_dir, "labels_csv")
            os.makedirs(csv_dir, exist_ok=True)
            csv_path = os.path.join(csv_dir, f"{base_name}.csv")
            self._save_csv(csv_path, img_name, img_w, img_h, items)
            saved_formats.append("CSV")

        item = self.list_widget.item(self.current_idx)
        if items:
            item.setForeground(QColor(0, 150, 0))
            item.setToolTip("已标注")
        else:
            item.setForeground(QColor(0, 0, 0))
            item.setToolTip("未标注")

        if not silent:
            fmt_str = ", ".join(saved_formats) if saved_formats else "无"
            self.status_bar.showMessage(f"已保存 ({fmt_str}): {base_name}", 3000)

    def _save_voc_xml(self, path, img_name, img_w, img_h, items):
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = "images"
        ET.SubElement(root, "filename").text = img_name
        ET.SubElement(root, "path").text = os.path.join("images", img_name)

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "Unknown"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img_w)
        ET.SubElement(size, "height").text = str(img_h)
        ET.SubElement(size, "depth").text = "3"

        ET.SubElement(root, "segmented").text = "0"

        for item in items:
            x, y, w, h = item.to_pixels(img_w, img_h)
            xmin = int(max(0, x))
            ymin = int(max(0, y))
            xmax = int(min(img_w, x + w))
            ymax = int(min(img_h, y + h))

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = item.class_name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bbox, "xmin").text = str(xmin)
            ET.SubElement(bbox, "ymin").text = str(ymin)
            ET.SubElement(bbox, "xmax").text = str(xmax)
            ET.SubElement(bbox, "ymax").text = str(ymax)

        rough = ET.tostring(root, encoding="unicode")
        reparsed = minidom.parseString(rough)
        pretty = reparsed.toprettyxml(indent="  ")
        lines = [line for line in pretty.split('\n') if line.strip()]
        pretty = '\n'.join(lines)

        with open(path, 'w', encoding='utf-8') as f:
            f.write(pretty)

    def _save_csv(self, path, img_name, img_w, img_h, items):
        lines = ["filename,width,height,class,xmin,ymin,xmax,ymax"]
        for item in items:
            x, y, w, h = item.to_pixels(img_w, img_h)
            xmin = int(max(0, x))
            ymin = int(max(0, y))
            xmax = int(min(img_w, x + w))
            ymax = int(min(img_h, y + h))
            lines.append(f"{img_name},{img_w},{img_h},{item.class_name},{xmin},{ymin},{xmax},{ymax}")

        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines) + '\n')

    def clear_current_annotations(self):
        self.scene.delete_all_rects()
        self.status_bar.showMessage("已清空当前标注", 2000)

    def next_image(self):
        if self.current_idx < len(self.current_image_list) - 1:
            self.show_image(self.current_idx + 1)

    def prev_image(self):
        if self.current_idx > 0:
            self.show_image(self.current_idx - 1)

    def on_list_item_clicked(self, item):
        idx = self.list_widget.row(item)
        self.show_image(idx)

    def on_rect_created(self, rect_item):
        self.status_bar.showMessage(
            f"创建: {rect_item.class_name} [{rect_item.rect().width():.0f}x{rect_item.rect().height():.0f}] | "
            f"右键删除 | 已选: {self._get_selected_formats_str()}",
            3000
        )

    def on_rect_deleted(self, rect_item):
        self.status_bar.showMessage("已删除标注框", 2000)

    def _get_selected_formats_str(self):
        fmts = []
        if self.chk_yolo_norm.isChecked(): fmts.append("YOLO归一化")
        if self.chk_yolo_pixel.isChecked(): fmts.append("YOLO像素")
        if self.chk_voc.isChecked(): fmts.append("VOC")
        if self.chk_csv.isChecked(): fmts.append("CSV")
        return ", ".join(fmts) if fmts else "无"

    def on_class_changed(self, index):
        class_id = index
        class_name = self.class_list[index][0] if index < len(self.class_list) else f"Class_{index}"
        self.scene.set_class(class_id, class_name)

    def add_class(self):
        name, ok = QInputDialog.getText(self, "添加类别", "类别名称:")
        if ok and name:
            class_id = len(self.class_list)
            self.class_list.append((name, class_id))
            self.class_combo.addItem(f"{name} ({class_id})")
            self.class_combo.setCurrentIndex(class_id)

    def closeEvent(self, event):
        if self.current_idx >= 0:
            self.save_current_annotation(silent=True)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    app.setStyleSheet("""
        QMainWindow { background-color: #f5f5f5; }
        QGroupBox {
            font-weight: bold;
            border: 1px solid #ccc;
            border-radius: 6px;
            margin-top: 10px;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QPushButton {
            border-radius: 4px;
            padding: 6px 12px;
        }
        QPushButton:hover { background-color: #e0e0e0; }
        QLineEdit {
            padding: 4px;
            border: 1px solid #bbb;
            border-radius: 4px;
        }
        QListWidget {
            border: 1px solid #ccc;
            border-radius: 4px;
        }
        QListWidget::item:selected {
            background-color: #2196F3;
            color: white;
        }
        QCheckBox { padding: 2px 0; }
    """)

    window = VideoAnnotationTool()
    window.show()
    sys.exit(app.exec_())
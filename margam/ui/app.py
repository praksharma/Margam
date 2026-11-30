"""Block-based baseline Poisson workflow with background training."""
from uuid import uuid4
from copy import deepcopy
from dataclasses import replace,asdict
from pathlib import Path
import json
from ..recipes import dsgnar, fbpinn, baseline, self_adaptive, learning_rate_annealing, expert, scale, gradient_enhanced, residual_attention, COMPACT_RECIPES, TRAINER_RECIPES
from ..templates.poisson import PoissonConfig, make_poisson_reference
from ..templates.predefined_pdes import PREDEFINED_PDES
from ..templates.examples import EXAMPLE_PROBLEMS,example_config
from ..templates.heat import heat_demo_config
from ..templates.incompressible_flow import flow_demo_config
from ..components.outputs import OutputRequest, ReferenceSource
from ..components.expressions import Expression
from ..components.prepared_data import reference_values
from ..components.export import export_csv
from ..components.losses import LOSS_FORMULATIONS
from ..components.sampling import SAMPLERS
from ..components.network_config import NETWORK_NAMES, OPTION_SCHEMAS, network_options
from .plots import RectanglePreview
from .output_views import OutputViews, OUTPUT_KINDS, output_enabled
from .training import IsolatedTrainingWorker as TrainingWorker,IsolatedEvaluationWorker as EvaluationWorker
from .canvas_view import CanvasView
from .block_library import BlockLibrary, QuickInsert
from .block_catalogue import KINDS, describe_block
from .ports import INPUTS, OUTPUTS, compatible
from .edit_history import EditCommand
from .setting_help import HelpFormLayout, show_information
from .device_settings import DeviceSettings, same_physics
from .job_limits import JobLimits
from .burgers_reference_example import BurgersReferenceExample
from .jorvik_geometry import JorvikGeometryActions
from .project_workspace import ProjectWorkspace
from .inverse_actions import InverseActions
from .canvas_tools import CanvasTools
from .recent_models import RecentModels
from .block_labels import BlockLabels, TYPE_NAMES, block_tooltip, literal_tooltip
from .desktop_state import DesktopState
from .data_mapping import DataMappingDialog
from .graph_model import role, PARAMETERS, OWNERS, parameters_for, overlay, assemble, encode_parameter
from .run_document import capture_run, save_run, load_run
from .model_document import capture_model, decode_document, read_model, write_model, unique_keys, MAX_BYTES
from .theme import colors, configure_theme, theme_name
from .icons import icon
from PySide6.QtCore import Qt, QPointF, QTimer, Signal, Slot, QMimeData, QSize, QUrl, QStandardPaths
from shiboken6 import isValid
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QActionGroup, QUndoStack, QAction, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QDockWidget, QGraphicsView,
    QGraphicsScene, QGraphicsRectItem, QGraphicsEllipseItem, QGraphicsPathItem,
    QGraphicsItem, QWidget, QVBoxLayout, QLabel, QFormLayout, QLineEdit,
    QMenu, QPlainTextEdit, QScrollArea, QComboBox, QDoubleSpinBox,
    QSpinBox, QPushButton, QToolButton, QProgressBar, QHBoxLayout, QCheckBox, QMessageBox, QFileDialog, QInputDialog, QDialog, QDialogButtonBox,
)


class Port(QGraphicsEllipseItem):
    def __init__(self, node, output, spec, y=40):
        super().__init__(-6, -6, 12, 12, node)
        self.output = output
        self.name = spec.name
        self.data_type = spec.data_type
        self.label = spec.label
        self.wire_candidate = None
        self.setPos(170 if output else 0, y)
        self.setBrush(QColor(colors()['highlight']))
        self.setPen(QPen(QColor(colors()['base']), 2))
        from .graph_explanations import port_text
        self.setToolTip(literal_tooltip(port_text(self)))
        self.setZValue(2)

    def paint(self, painter, option, widget=None):
        painter.save()
        if self.wire_candidate == 'compatible':
            halo = QColor(colors()['highlight'])
            halo.setAlpha(95)
            painter.setBrush(halo)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(-11, -11, 22, 22)
            super().paint(painter, option, widget)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(colors()['highlight']), 2))
            painter.drawEllipse(-8, -8, 16, 16)
        elif self.wire_candidate == 'incompatible':
            painter.setOpacity(0.35)
            super().paint(painter, option, widget)
        else:
            super().paint(painter, option, widget)
        painter.restore()

    def mousePressEvent(self, event):
        if event.button()==Qt.MouseButton.LeftButton and self.output and not self.scene().locked:
            self.scene().begin_wire(self)
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event):
        if self.scene().pending:
            self.scene().pending.update_path(event.scenePos())

    def mouseReleaseEvent(self, event):
        self.scene().finish_wire(event.scenePos(), event.screenPos())


class Wire(QGraphicsPathItem):
    def __init__(self, source, target=None):
        super().__init__()
        self.source, self.target = source, target
        self.setPen(QPen(QColor(colors()['highlight']), 2))
        self.setZValue(-1)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.update_path()

    def update_path(self, end=None):
        a = self.source.scenePos()
        b = self.target.scenePos() if self.target else (end or a)
        bend = max(60, abs(b.x() - a.x()) / 2)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(bend, 0), b - QPointF(bend, 0), b)
        self.route_status='curved'
        scene=self.source.scene()
        if self.target is not None and scene is not None and scene.route_wires:
            from .wire_routing import route,MAX_BLOCKS
            nodes=scene.nodes()
            if len(nodes)<=MAX_BLOCKS:
                source=self.source.parentItem();target=self.target.parentItem()
                if source in nodes and target in nodes:
                    rectangles=[]
                    for node in nodes:
                        rect=node.sceneBoundingRect()
                        rectangles.append((rect.left(),rect.top(),rect.right(),rect.bottom()))
                    points=route((a.x(),a.y()),(b.x(),b.y()),rectangles,nodes.index(source),nodes.index(target))
                    if points is not None:
                        path=QPainterPath(QPointF(*points[0]))
                        for point in points[1:]:path.lineTo(QPointF(*point))
                        self.route_status='routed'
            if self.route_status!='routed':self.route_status='fallback'
        self.setPath(path)
        from .graph_explanations import wire_text
        text=wire_text(self)
        if self.route_status=='fallback':text+='\n\nRouting fallback: no clear route in the bounded lane search, or more than 64 blocks. Move overlapping blocks or use Auto arrange.'
        self.setToolTip(literal_tooltip(text))

    def paint(self,painter,option,widget=None):
        painter.save()
        if self.isSelected() or getattr(self,'dependency_highlight',False):
            pen=QPen(QColor(colors()['highlight']),4);painter.setPen(pen);painter.drawPath(self.path())
            for port in (self.source,self.target) if self.isSelected() else ():
                if port is not None:
                    point=self.mapFromScene(port.scenePos());painter.drawEllipse(point,10,10)
        else:super().paint(painter,option,widget)
        painter.restore()

    def mousePressEvent(self, event):
        if event.button()==Qt.MouseButton.RightButton and self.isSelected():
            event.accept();return
        if event.button()==Qt.MouseButton.LeftButton and (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and self.scene() is not None and not self.scene().locked and self.source is not None:
            self.scene().begin_wire(self.source)
            if self.scene().pending is not None:
                self.scene().pending.update_path(event.scenePos())
            event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.scene() is not None and self.scene().pending is not None:
            self.scene().pending.update_path(event.scenePos())
            event.accept();return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.scene() is not None and self.scene().pending is not None:
            self.scene().finish_wire(event.scenePos(), event.screenPos())
            event.accept();return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if not self.isSelected():
            self.scene().clearSelection();self.setSelected(True)
        self.scene().wireContextRequested.emit(self, event.screenPos())
        event.accept()


from ..execution.graph import ExecutableGraph,CORE_KINDS


class Node(QGraphicsRectItem):
    def __init__(self, title, detail, x, y):
        super().__init__(0, 0, 170, 80)
        self.title, self.detail = title, detail
        self.kind = KINDS[title]
        self.type_title=TYPE_NAMES[self.kind]
        self.identifier = uuid4().hex
        self.settings = {"resolution": 101, "history_limit": 10000}
        if self.kind in ('evaluation_points','reference_data'):self.settings['source_data']={}
        if self.kind in PARAMETERS:self.settings["parameters"]=parameters_for(self.kind)
        self.setBrush(QColor(colors()['base']))
        self.setPen(QPen(QColor(colors()['border']), 1.5))
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable |
                      QGraphicsItem.GraphicsItemFlag.ItemIsSelectable |
                      QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        specs=INPUTS[self.kind]
        self.inputs={spec.name:Port(self,False,spec,80*(index+1)/(len(specs)+1))
                     for index,spec in enumerate(specs)}
        self.input=next(iter(self.inputs.values()),None)
        spec=OUTPUTS[self.kind]
        self.output=Port(self,True,spec) if spec else None
        if self.kind=='annotation':
            self.settings['annotation_text']='Write a note…';self.setRect(0,0,280,150)
        self.setPos(x, y)

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        painter.setPen(QColor(colors()['text']))
        if getattr(self,'dependency_highlight',False):
            painter.save();painter.setPen(QPen(QColor(colors()['highlight']),3,Qt.PenStyle.DashLine));painter.drawRect(self.rect().adjusted(3,3,-3,-3));painter.restore()
        if self.kind=='annotation':
            top=10
            if self.settings.get('label'):
                painter.drawText(12,23,painter.fontMetrics().elidedText(self.title,Qt.TextElideMode.ElideRight,256));top=30
            painter.drawText(self.rect().adjusted(12,top,-12,-10),Qt.TextFlag.TextWordWrap,self.settings.get('annotation_text',''));return
        metrics=painter.fontMetrics()
        painter.drawText(12,23,metrics.elidedText(self.title,Qt.TextElideMode.ElideRight,146))
        painter.setPen(QColor(colors()['muted']))
        words=self.detail.split();lines=['']
        for word in words:
            candidate=(lines[-1]+' '+word).strip()
            if metrics.horizontalAdvance(candidate)>146 and lines[-1] and len(lines)<2:lines.append(word)
            else:lines[-1]=candidate
        if self.kind in OUTPUT_KINDS:
            painter.drawText(12,44,metrics.elidedText(self.type_title if self.settings.get('label') else self.detail,Qt.TextElideMode.ElideRight,146))
            painter.setPen(QColor(colors()['highlight']))
            painter.drawText(12,66,metrics.elidedText(getattr(self,'result_status','Not run'),Qt.TextElideMode.ElideRight,146))
        elif self.settings.get('label'):
            painter.drawText(12,44,metrics.elidedText(self.type_title,Qt.TextElideMode.ElideRight,146))
            painter.drawText(12,64,metrics.elidedText(self.detail,Qt.TextElideMode.ElideRight,146))
        else:
            for index,line in enumerate(lines):painter.drawText(12,44+20*index,metrics.elidedText(line,Qt.TextElideMode.ElideRight,146))

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.RightButton and self.isSelected():event.accept();return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        if not self.isSelected():
            self.scene().clearSelection();self.setSelected(True)
        self.scene().blockContextRequested.emit(self, event.screenPos())
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.scene().clearSelection()
        self.setSelected(True)
        self.scene().blockOpened.emit(self)
        event.accept()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene():
            for wire in self.scene().wires:
                wire.update_path()
        return super().itemChange(change, value)


class Canvas(QGraphicsScene,ExecutableGraph):
    graphChanged = Signal()
    presentationChanged = Signal()
    blockOpened = Signal(object)
    blockContextRequested = Signal(object, object)
    wireContextRequested = Signal(object, object)
    wireDropQuickInsertRequested = Signal(object, object, object)
    connectionRejected = Signal(str)

    def __init__(self):
        super().__init__()
        self.wires, self.pending = [], None
        self.locked = False
        self.show_grid=False;self.snap_grid=False;self.route_wires=False;self.grid_spacing=20
        self._drag_anchor=None
        self.edit_handler = None
        self._move_start = {}
        self.setSceneRect(-5000, -5000, 10000, 10000)
        self.setBackgroundBrush(QColor(colors()['canvas']))

    def reroute_wires(self):
        for wire in self.wires:wire.update_path()

    def snap_point(self,point):
        return QPointF(round(point.x()/self.grid_spacing)*self.grid_spacing,round(point.y()/self.grid_spacing)*self.grid_spacing) if self.snap_grid else QPointF(point)

    def drawBackground(self,painter,rect):
        super().drawBackground(painter,rect)
        if not self.show_grid:return
        import math
        zoom=self.views()[0].transform().m11() if self.views() else 1.
        step=self.grid_spacing*max(1,math.ceil(8/(self.grid_spacing*zoom)))
        painter.save();painter.setPen(QPen(QColor(colors()['grid']),0))
        for x in range(math.floor(rect.left()/step)*step,math.ceil(rect.right())+1,step):painter.drawLine(QPointF(x,rect.top()),QPointF(x,rect.bottom()))
        for y in range(math.floor(rect.top()/step)*step,math.ceil(rect.bottom())+1,step):painter.drawLine(QPointF(rect.left(),y),QPointF(rect.right(),y))
        painter.restore()

    def edit(self,text,redo,undo):
        if self.edit_handler is None:redo()
        else:self.edit_handler(text,redo,undo)

    def mousePressEvent(self,event):
        self._move_start={node:QPointF(node.pos()) for node in self.nodes()} if event.button()==Qt.MouseButton.LeftButton and not self.locked else {}
        item=self.itemAt(event.scenePos(),self.views()[0].transform()) if self.views() else None
        while item is not None and not isinstance(item,Node):item=item.parentItem()
        self._drag_anchor=item
        super().mousePressEvent(event)

    def mouseReleaseEvent(self,event):
        super().mouseReleaseEvent(event)
        moves=[(node,old,QPointF(node.pos())) for node,old in self._move_start.items()
               if node.scene() is self and node.pos()!=old]
        anchor=self._drag_anchor;self._drag_anchor=None
        if moves and self.snap_grid and anchor is not None and any(node is anchor for node,_,_ in moves) and not self.locked:
            delta=self.snap_point(anchor.pos())-anchor.pos()
            for node,_,_ in moves:node.setPos(node.pos()+delta)
            moves=[(node,old,QPointF(node.pos())) for node,old,_ in moves if node.pos()!=old]
        self._move_start={}
        if moves and not self.locked:
            def place(use_new):
                for node,old,new in moves:node.setPos(new if use_new else old)
            self.edit('Move blocks',lambda:place(True),lambda:place(False))

    def cancel_wire(self):
        for node in self.nodes():
            for port in node.inputs.values():
                if port.wire_candidate is not None:
                    port.wire_candidate = None
                    port.update()
        if self.pending is not None:
            self.removeItem(self.pending)
            self.pending=None

    def begin_wire(self, source):
        if self.locked or source is None or not source.output or source.scene() is not self:
            return
        self.cancel_wire()
        self.pending = Wire(source)
        self.addItem(self.pending)
        for node in self.nodes():
            for port in node.inputs.values():
                port.wire_candidate = 'compatible' if self.connection_error(source, port) is None else 'incompatible'
                port.update()

    def connect_ports(self, source, target):
        if self.locked:raise ValueError('Connections are locked during training.')
        error=self.connection_error(source,target)
        if error:raise ValueError(error)
        wire=Wire(source,target)
        def add():
            self.addItem(wire);self.wires.append(wire);wire.update_path()
            self.graphChanged.emit()
        def remove():
            self.wires.remove(wire);self.removeItem(wire)
            self.graphChanged.emit()
        self.edit('Connect blocks',add,remove)
        return wire

    def finish_wire(self, position, screen_position=None):
        if self.pending is None:return
        source=self.pending.source
        targets=[item for item in self.items(position) if isinstance(item,Port) and not item.output]
        self.cancel_wire()
        if self.locked:return
        if targets:
            try:self.connect_ports(source,targets[0])
            except ValueError as error:self.connectionRejected.emit(str(error))
            return
        if screen_position is not None and (position-source.scenePos()).manhattanLength()>=24:
            self.wireDropQuickInsertRequested.emit(source, position, screen_position)

    def connect_nodes(self, source, target, input_name=None):
        if input_name is None and source.output is not None:
            matches=[port for port in target.inputs.values() if compatible(source.output.data_type,port.data_type)]
            if matches:input_name=matches[0].name
        port=target.inputs.get(input_name)
        return self.connect_ports(source.output,port)

    def nodes(self):
        return [item for item in self.items() if isinstance(item, Node)]

    def delete_selection(self,text='Delete selection'):
        if self.locked:return
        self.cancel_wire()
        selected = set(self.selectedItems())
        nodes=[item for item in selected if isinstance(item,Node)]
        wires=[wire for wire in self.wires if wire in selected or
               wire.source.parentItem() in selected or wire.target.parentItem() in selected]
        if not nodes and not wires:return
        changed=self.presentationChanged if nodes and all(n.kind=='annotation' for n in nodes) and not wires else self.graphChanged
        def remove():
            self.cancel_wire()
            for wire in wires:self.wires.remove(wire);self.removeItem(wire)
            for node in nodes:self.removeItem(node)
            changed.emit()
        def restore():
            self.clearSelection()
            for node in nodes:self.addItem(node);node.setSelected(True)
            for wire in wires:
                self.addItem(wire);self.wires.append(wire);wire.update_path()
                wire.setSelected(wire in selected)
            changed.emit()
        self.edit(text,remove,restore)



class Window(BlockLabels,InverseActions,CanvasTools,RecentModels,DeviceSettings,JobLimits,BurgersReferenceExample,JorvikGeometryActions,QMainWindow):
    def __init__(self,state_directory=None):
        super().__init__()
        self.undo_stack=QUndoStack(self)
        self.undo_stack.setUndoLimit(100)
        self._resetting=False
        self._history_replaying=False
        self._history_epoch=0
        self.application_device = 'auto'
        self.job_time_limit_seconds = 0
        self.config = PoissonConfig()
        self.worker = None
        self.loaded_checkpoint = None
        self.result = None
        self.monitor_records = {}
        self.active_monitors = set()
        self.last_run = None
        self.rectangle_previews = {}
        self.quick_insert = None
        self._closing = False
        self.model_path = None
        self.project_workspace = ProjectWorkspace()
        self._paste_serial = 0
        self.setWindowTitle('Margam · baseline PINN builder')
        self.resize(1480,950)
        configure_theme(QApplication.instance(),'light')
        toolbar=self.addToolBar('Model');self.model_toolbar=toolbar
        toolbar.setIconSize(QSize(20,20));toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.load_action=QAction('2D Poisson — rectangle (reset)',self)
        self.load_action.triggered.connect(lambda:self.request_template(False))
        self.heat_action=QAction('2D steady heat conduction',self)
        self.heat_action.triggered.connect(lambda:self.request_template(True))
        self.zoom_in_action=toolbar.addAction('Zoom in')
        self.zoom_in_action.triggered.connect(lambda:self.view.zoom_by(1.2))
        self.zoom_out_action=toolbar.addAction('Zoom out')
        self.zoom_out_action.triggered.connect(lambda:self.view.zoom_by(1/1.2))
        self.pan_action=toolbar.addAction('Pan');self.pan_action.setCheckable(True)
        self.pan_action.setToolTip('Pan canvas with left drag · click again or press Esc to return to selection')
        self.pan_action.toggled.connect(lambda enabled:self.view.set_pan_mode(enabled))
        self.fit_action=toolbar.addAction('Fit model')
        self.fit_action.triggered.connect(self.fit_model)
        self.actual_size_action=toolbar.addAction('100%')
        self.actual_size_action.triggered.connect(lambda:self.view.actual_size())
        self.zoom_label=QToolButton();self.zoom_label.setText('100%');self.zoom_label.setObjectName('toolbar_zoom_preset')
        self.zoom_label.setToolTip('Canvas zoom level · click to choose a zoom preset')
        self.zoom_label.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.zoom_menu=QMenu(self.zoom_label)
        for percent in (50,75,100,125,150,200):
            self.zoom_menu.addAction(f'{percent}%').triggered.connect(lambda checked=False,p=percent:self.view.set_zoom(p/100.))
        self.zoom_menu.addSeparator()
        self.zoom_menu.addAction('Fit model').triggered.connect(self.fit_model)
        self.zoom_menu.addAction('Fit selection').triggered.connect(self.fit_selection)
        self.zoom_label.setMenu(self.zoom_menu)
        toolbar.addWidget(self.zoom_label)
        self.delete_action=toolbar.addAction('Delete selected')
        self.delete_action.setShortcut('Delete')
        self.delete_action.triggered.connect(self.delete_selected)
        toolbar.addSeparator()
        self.validate_button=QPushButton('Validate')
        self.validate_button.clicked.connect(self.show_validation_report)
        self.train_button=QPushButton('Train PINN')
        self.train_button.clicked.connect(self.show_run_summary)
        self.cancel_button=QPushButton('Stop')
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_training)
        for button in [self.validate_button,self.train_button,self.cancel_button]:toolbar.addWidget(button)
        self.solution_explorer_button=QPushButton('Solution Explorer')
        self.solution_explorer_button.setObjectName('toolbar_solution_explorer')
        self.solution_explorer_button.setToolTip('Open the dedicated Solution Explorer window for 1D, 2D, 3D, and parametric results (Ctrl+Shift+V)')
        self.solution_explorer_button.clicked.connect(lambda:self.show_solution_explorer())
        toolbar.addWidget(self.solution_explorer_button)
        self.progress_bar=QProgressBar();self.progress_bar.setMaximumWidth(210)
        self.progress_bar.setRange(0,self.config.iterations);self.progress_bar.setValue(0)
        toolbar.addWidget(self.progress_bar)
        self.scene=Canvas()
        self.scene.project_workspace=lambda:self.project_workspace
        self.scene.execution_device=self.execution_device
        self.view=CanvasView(self.scene)
        self.view.panModeChanged.connect(self.pan_action.setChecked)
        self.view.blockInsertRequested.connect(self.add_node)
        self.view.quickInsertRequested.connect(self.show_quick_insert)
        self.view.zoomChanged.connect(lambda value:self.zoom_label.setText(f"{value*100:.0f}%"))
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setCentralWidget(self.view)
        self.library=BlockLibrary()
        self.library.blockActivated.connect(self.add_node)
        self.library_dock=self.dock('Block library',self.library,Qt.DockWidgetArea.LeftDockWidgetArea)
        properties=QWidget();layout=QVBoxLayout(properties)
        self.name=QLineEdit();self.name.setReadOnly(True)
        self.detail=QLineEdit();self.detail.setReadOnly(True)
        layout.addWidget(QLabel('Selected block'));layout.addWidget(self.name);layout.addWidget(self.detail)
        self.property_scroll=QScrollArea();self.property_scroll.setWidgetResizable(True)
        self.property_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.property_scroll)
        self.validation=QLabel('');self.validation.setWordWrap(True);layout.addWidget(self.validation)
        self.properties_dock=self.dock('Properties',properties,Qt.DockWidgetArea.RightDockWidgetArea)
        self.properties_dock.setMinimumWidth(340)
        self.log=QPlainTextEdit();self.log.setReadOnly(True)
        self.messages_dock=self.dock('Messages',self.log,Qt.DockWidgetArea.BottomDockWidgetArea)
        self.messages_dock.hide()
        self.output_views=OutputViews(self)
        self.error_norm_dialogs={}
        self.sample_point_dialogs={}
        self.setup_menus()
        self.force_stop_action=self.run_menu.addAction('Force stop numerical process (discard job)');self.force_stop_action.setEnabled(False);self.force_stop_action.triggered.connect(self.force_stop_training)
        self.setup_icons()
        self.scene.blockOpened.connect(self.open_block)
        self.scene.connectionRejected.connect(self.connection_rejected)
        self.scene.blockContextRequested.connect(self.show_block_menu)
        self.scene.wireContextRequested.connect(self.show_wire_menu)
        self.scene.wireDropQuickInsertRequested.connect(lambda source,pos,screen:self.show_quick_insert(pos,screen,source))
        self.scene.selectionChanged.connect(self.selection_changed)
        self.populate_template()
        self.scene.graphChanged.connect(self.graph_changed)
        self.scene.edit_handler=self.push_edit
        self.scene.selectionChanged.emit()
        self.log.appendPlainText('Poisson template: Δu + c = 0. Select a block to configure it, validate, then train. Plot views are optional; add and connect an output block, then double-click it to open its view.\nBoundary sets are sampled first; assign a constant condition to each side in the BC block.')
        self.undo_stack.cleanChanged.connect(self.update_document_title)
        self.update_document_title()
        self.statusBar().showMessage('Ready · rectangle Poisson template · select blocks to edit settings')
        QTimer.singleShot(0,self.fit_model)
        from .automation_server import AutomationServer
        self.automation_server=AutomationServer(self)
        self.automation_panel=None
        automation=self.menuBar().addMenu('Automation')
        self.menuBar().removeAction(automation.menuAction())
        self.menuBar().insertMenu(next(a for a in self.menuBar().actions() if a.text()=='Help'),automation)
        self.automation_action=automation.addAction('MCP server…')
        self.automation_action.triggered.connect(self.show_automation_server)
        self.desktop_state=None
        if state_directory is not False:
            try:
                self.desktop_state=DesktopState(self,state_directory)
                self.desktop_state.restore()
                QTimer.singleShot(0,self.desktop_state.offer_recovery)
            except OSError as error:self.statusBar().showMessage('Local preferences unavailable: '+str(error))

    def show_automation_server(self):
        from .automation_server import AutomationPanel
        if self.automation_panel is None:
            self.automation_panel=AutomationPanel(self,self.automation_server)
        self.automation_panel.show();self.automation_panel.raise_()
        return self.automation_panel

    def setup_icons(self):
        actions={
            'open_model_action':'open','save_model_action':'save','save_as_action':'save',
            'open_run_action':'open','save_run_action':'save','load_action':'examples',
            'heat_action':'examples','flow_action':'examples','zoom_in_action':'zoom_in',
            'zoom_out_action':'zoom_out','pan_action':'pan','fit_action':'fit',
            'actual_size_action':'actual','delete_action':'delete','undo_action':'undo',
            'redo_action':'redo','copy_action':'copy','cut_action':'cut','paste_action':'paste',
            'check_action':'check','run_action':'play','stop_action':'stop',
            'open_output_action':'solution','project_data_action':'reference_data',
        }
        for attribute,glyph in actions.items():
            action=getattr(self,attribute);action.setIcon(icon(glyph));action.setIconVisibleInMenu(True)
            if not action.toolTip():action.setToolTip(action.text())
        for action in self.example_actions.values():action.setIcon(icon('examples'))
        self.examples_menu.setIcon(icon('examples'))
        for button,glyph in ((self.validate_button,'check'),(self.train_button,'play'),(self.cancel_button,'stop')):
            button.setIcon(icon(glyph))
        for menu in self.menuBar().actions():
            for action in menu.menu().actions():
                glyph={'Quit':'quit','Help':'help','Block capabilities':'help','Select all blocks':'domain','Reset panel layout':'fit'}.get(action.text())
                if glyph:action.setIcon(icon(glyph))
                elif menu.text()=='Help':action.setIcon(icon('help'))

    def showEvent(self, event):
        super().showEvent(event)
        if not getattr(self, '_initial_layout_fitted', False):
            self._initial_layout_fitted = True
            QTimer.singleShot(0, self.fit_model)

    def setup_menus(self):
        file_menu=self.menuBar().addMenu('File')
        self.new_model_action=file_menu.addAction('New blank model');self.new_model_action.setShortcut('Ctrl+N');self.new_model_action.triggered.connect(self.new_blank_model)
        self.open_model_action=file_menu.addAction('Open model…')
        self.open_model_action.setShortcut('Ctrl+O');self.open_model_action.triggered.connect(self.open_model)
        self.recent_models_menu=file_menu.addMenu('Recent models')
        self.recent_models_menu.setToolTipsVisible(True)
        self.recent_models_menu.aboutToShow.connect(self.refresh_recent_models)
        self.save_model_action=file_menu.addAction('Save model')
        self.save_model_action.setShortcut('Ctrl+S');self.save_model_action.triggered.connect(lambda:self.save_model())
        self.save_as_action=file_menu.addAction('Save model as…')
        self.save_as_action.setShortcut('Ctrl+Shift+S');self.save_as_action.triggered.connect(self.save_model_as)
        self.open_run_action=file_menu.addAction('Open saved run…')
        self.open_run_action.triggered.connect(lambda:self.open_saved_run())
        self.study_results_action=file_menu.addAction('Open study results…');self.study_results_action.setIcon(icon('comparison'));self.study_results_action.triggered.connect(self.show_study_results)
        self.save_run_action=file_menu.addAction('Save run and checkpoint…')
        self.save_run_action.triggered.connect(lambda:self.save_current_run())
        self.save_run_action.setEnabled(False)
        self.export_diagram_action=file_menu.addAction('Export diagram image…')
        self.export_diagram_action.setIcon(icon('export'))
        self.export_diagram_action.triggered.connect(lambda:self.export_diagram_image())
        file_menu.addSeparator()
        self.load_action.setShortcut('')
        self.examples_menu=file_menu.addMenu('Examples')
        self.examples_menu.addAction(self.load_action)
        self.examples_menu.addAction(self.heat_action)
        self.flow_action=self.examples_menu.addAction('2D incompressible flow');self.flow_action.triggered.connect(lambda:self.request_template('flow'))
        self.prepared_example_action=self.examples_menu.addAction('2D prepared triangle · imported data');self.prepared_example_action.triggered.connect(self.request_training_data_example)
        self.examples_menu.addSeparator()
        self.examples_1d_menu=self.examples_menu.addMenu('1D examples');self.examples_1d_menu.setIcon(icon('examples'))
        self.examples_3d_menu=self.examples_menu.addMenu('3D examples');self.examples_3d_menu.setIcon(icon('examples'))
        self.examples_parametric_menu=self.examples_menu.addMenu('Parametric examples');self.examples_parametric_menu.setIcon(icon('examples'))
        self.inverse_example_action=self.examples_1d_menu.addAction('Inverse Burgers · 1D + time');self.inverse_example_action.setIcon(icon('inverse_recipe'));self.inverse_example_action.triggered.connect(lambda:self.load_inverse_example() if not self.is_running() and not self.scene.locked and self.confirm_discard() else False)
        self.burgers_reference_action=self.examples_1d_menu.addAction('Burgers with reference data · 1D + time');self.burgers_reference_action.setIcon(icon('reference_data'));self.burgers_reference_action.triggered.connect(self.request_burgers_reference_example)
        self.evaluation_example_action=self.examples_1d_menu.addAction('Supplied evaluation points · 1D');self.evaluation_example_action.triggered.connect(self.request_evaluation_example)
        self.expert_examples_menu=self.examples_menu.addMenu('Expert PINN examples');self.expert_examples_menu.setIcon(icon('expert_recipe'))
        self.scale_examples_menu=self.examples_menu.addMenu('Scale-PINN examples');self.scale_examples_menu.setIcon(icon('scale_recipe'))
        self.gpinn_examples_menu=self.examples_menu.addMenu('gPINN examples');self.gpinn_examples_menu.setIcon(icon('gpinn_recipe'))
        self.dsgnar_examples_menu=self.examples_menu.addMenu('DSGNAR examples');self.dsgnar_examples_menu.setIcon(icon('dsgnar_recipe'))
        self.fbpinn_examples_menu=self.examples_menu.addMenu('FBPINN examples');self.fbpinn_examples_menu.setIcon(icon('fbpinn_recipe'))
        self.rba_examples_menu=self.examples_menu.addMenu('RBA examples');self.rba_examples_menu.setIcon(icon('rba_recipe'))
        self.example_actions={}
        for identifier,example in EXAMPLE_PROBLEMS.items():
            cfg_ex=example_config(identifier)
            cfg_shape=cfg_ex.shape
            menu=self.dsgnar_examples_menu if identifier.startswith('dsgnar_') else self.fbpinn_examples_menu if identifier.startswith('fbpinn_') else self.rba_examples_menu if identifier.startswith('rba_') else self.gpinn_examples_menu if identifier.startswith('gpinn_') else self.scale_examples_menu if identifier.startswith('scale_') else self.expert_examples_menu if identifier.startswith('expert_') else self.examples_parametric_menu if cfg_ex.parametric_axes else self.examples_3d_menu if cfg_shape in ('Box3D','SpaceTime3D','SphereObstacle3D') else self.examples_1d_menu if cfg_shape in ('Interval','SpaceTime1D') else self.examples_menu
            action=menu.addAction(example.label);action.setToolTip(example.description)
            action.triggered.connect(lambda checked=False,key=identifier:self.request_example(key));self.example_actions[identifier]=action
        recipes=file_menu.addMenu('Insert PINN recipe');recipes.setIcon(icon('recipe'))
        for recipe in COMPACT_RECIPES.values():
            recipes.addAction(recipe.NAME+' · compact').triggered.connect(lambda checked=False,r=recipe:self.add_node(r.NAME))
            recipes.addAction(recipe.NAME+' · expanded').triggered.connect(lambda checked=False,r=recipe:self.insert_expanded_recipe(r))
        self.recipe_menu=recipes
        file_menu.addSeparator()
        file_menu.addAction('Quit').triggered.connect(self.close)
        file_menu.actions()[-1].setShortcut('Ctrl+Q')
        edit=self.menuBar().addMenu('Edit')
        self.undo_action=edit.addAction('Undo');self.undo_action.setShortcut('Ctrl+Z')
        self.redo_action=edit.addAction('Redo');self.redo_action.setShortcuts(['Ctrl+Y','Ctrl+Shift+Z'])
        for action,callback in [(self.undo_action,self.undo_edit),(self.redo_action,self.redo_edit)]:
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.view.addAction(action);action.triggered.connect(callback)
        self.undo_stack.indexChanged.connect(self.update_history_actions)
        self.undo_stack.undoTextChanged.connect(self.update_history_actions)
        self.undo_stack.redoTextChanged.connect(self.update_history_actions)
        self.update_history_actions()
        edit.addSeparator()
        self.copy_action=edit.addAction('Copy blocks');self.copy_action.setShortcut('Ctrl+C')
        self.cut_action=edit.addAction('Cut blocks');self.cut_action.setShortcut('Ctrl+X')
        self.paste_action=edit.addAction('Paste blocks');self.paste_action.setShortcut('Ctrl+V')
        for action,callback in [(self.copy_action,self.copy_blocks),(self.cut_action,self.cut_blocks),(self.paste_action,self.paste_blocks)]:
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.view.addAction(action);action.triggered.connect(callback)
        QApplication.clipboard().dataChanged.connect(self.update_clipboard_actions)
        edit.addSeparator()
        edit.addAction(self.delete_action)
        self.delete_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.addAction(self.delete_action)
        select_all=edit.addAction('Select all blocks')
        select_all.setShortcut('Ctrl+A')
        select_all.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.addAction(select_all)
        select_all.triggered.connect(self.select_all_blocks)
        self.add_note_action=edit.addAction('Add note');self.add_note_action.setIcon(icon('annotation'));self.add_note_action.triggered.connect(lambda:self.add_node('Note'))
        self.find_blocks_action=edit.addAction('Find in model…')
        self.find_blocks_action.setShortcut('Ctrl+F')
        self.find_blocks_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.addAction(self.find_blocks_action)
        self.find_blocks_action.triggered.connect(self.show_model_search)
        self.find_setting_action=edit.addAction('Find setting…');self.find_setting_action.setShortcut('Ctrl+Shift+P')
        self.find_setting_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut);self.view.addAction(self.find_setting_action)
        self.find_setting_action.triggered.connect(self.show_settings_search)
        self.setup_layout_menu()
        self.view_menu=self.menuBar().addMenu('View')
        for dock in [self.library_dock,self.properties_dock,self.messages_dock]:
            self.view_menu.addAction(dock.toggleViewAction())
        self.view_menu.addSeparator()
        self.project_data_action=self.view_menu.addAction('Project data overview…')
        self.project_data_action.triggered.connect(self.show_project_data)
        self.cleanup_datasets_action=self.view_menu.addAction('Clean up unused imports…')
        self.cleanup_datasets_action.setIcon(icon('delete'));self.cleanup_datasets_action.triggered.connect(self.show_dataset_cleanup)
        self.compare_histories_action=self.view_menu.addAction('Compare saved training histories…');self.compare_histories_action.setIcon(icon('comparison'));self.compare_histories_action.triggered.connect(self.show_history_comparison)
        self.compare_runs_action=self.view_menu.addAction('Compare saved predictions…');self.compare_runs_action.setIcon(icon('comparison'));self.compare_runs_action.triggered.connect(self.show_run_comparison)
        self.compare_models_action=self.view_menu.addAction('Compare model definitions…')
        self.compare_models_action.setIcon(icon('comparison'));self.compare_models_action.triggered.connect(self.show_model_comparison)
        for action,shortcuts in [(self.zoom_in_action,['Ctrl++','Ctrl+=']),(self.zoom_out_action,['Ctrl+-']),(self.actual_size_action,['Ctrl+0'])]:
            action.setShortcuts(shortcuts)
            action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            self.view.addAction(action);self.view_menu.addAction(action)
        self.view_menu.addAction(self.pan_action)
        self.view_menu.addAction(self.fit_action)
        self.fit_selection_action=self.view_menu.addAction('Fit selection')
        self.fit_selection_action.setIcon(icon('fit'))
        self.fit_selection_action.setToolTip('Fit the selected blocks in the canvas without moving them')
        self.fit_selection_action.setShortcut('Ctrl+Shift+F')
        self.fit_selection_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.addAction(self.fit_selection_action)
        self.fit_selection_action.triggered.connect(self.fit_selection)
        self.fit_selection_action.setEnabled(False)
        self.setup_canvas_tools()
        self.view_menu.addAction('Reset panel layout').triggered.connect(self.reset_panel_layout)
        self.open_output_action=self.view_menu.addAction('Open selected output')
        self.open_output_action.setEnabled(False)
        self.open_output_action.triggered.connect(self.open_selected_output)
        self.solution_explorer_action=self.view_menu.addAction('Open Solution Explorer…')
        self.solution_explorer_action.setIcon(icon('solution'))
        self.solution_explorer_action.setShortcut('Ctrl+Shift+V')
        self.solution_explorer_action.triggered.connect(lambda:self.show_solution_explorer())
        themes=self.view_menu.addMenu('Theme')
        self.theme_actions={}
        group=QActionGroup(self);group.setExclusive(True)
        for name in ['light','dark']:
            action=themes.addAction(name.capitalize())
            action.setCheckable(True);action.setChecked(name==theme_name())
            action.triggered.connect(lambda checked=False,n=name:configure_theme(QApplication.instance(),n))
            group.addAction(action);self.theme_actions[name]=action
        run=self.menuBar().addMenu('Run');self.run_menu=run
        self.check_action=run.addAction('Validate model')
        self.check_action.setShortcut('Ctrl+D')
        self.check_action.triggered.connect(self.validate_button.click)
        self.run_summary_action=run.addAction('Run summary…');self.run_summary_action.triggered.connect(self.show_run_summary)
        self.resource_probe_action=run.addAction('Resource probe…');self.resource_probe_action.setIcon(icon('time_limit'));self.resource_probe_action.triggered.connect(self.show_resource_probe)
        self.study_execution_action=run.addAction('Run saved study…');self.study_execution_action.setIcon(icon('play'));self.study_execution_action.triggered.connect(self.show_study_execution)
        self.study_preview_action=run.addAction('Parameter study…');self.study_preview_action.setIcon(icon('comparison'));self.study_preview_action.triggered.connect(self.show_design_points)
        self.slurm_export_action=run.addAction('Export study for Slurm…');self.slurm_export_action.setIcon(icon('export'));self.slurm_export_action.triggered.connect(self.show_slurm_export)
        self.run_action=run.addAction('Train PINN')
        self.run_action.setShortcut('F5');self.run_action.triggered.connect(self.train_button.click)
        self.evaluate_action=run.addAction('Evaluate outputs');self.evaluate_action.triggered.connect(self.evaluate_trained_outputs)
        self.stop_action=run.addAction('Stop')
        self.stop_action.setShortcut('Ctrl+Shift+T');self.stop_action.setEnabled(False)
        self.stop_action.triggered.connect(self.cancel_button.click)
        self.resume_action=run.addAction('Resume checkpoint…');self.resume_action.setEnabled(False)
        self.resume_action.triggered.connect(lambda:self.resume_training())
        self.setup_job_limit_menu()
        self.setup_device_menu()
        help_menu=self.menuBar().addMenu('Help')
        self.manual_action=help_menu.addAction('User manual');self.manual_action.setShortcut('F1')
        self.manual_action.triggered.connect(self.open_manual)
        help_menu.addAction('Quick start').triggered.connect(lambda:QMessageBox.information(
            self,'Build and train a PINN',
            'Press F1 for the illustrated user manual.\n\n'
            'Start with File → Examples → 1D examples → Poisson — baseline. '
            'Select a block to edit its settings, then Validate and Train PINN (F5).\n\n'
            'Open a connected Training Monitor or Solution Plot explicitly to see results. '
            'Comparison also requires a Reference block.\n\n'
            'Use the mouse wheel to zoom, the Pan button or Space+drag to pan, and Fit model to frame the graph. '
            'Add CSV Export or ParaView Export when you want to export predictions.'))
        help_menu.addAction('About Margam').triggered.connect(lambda:QMessageBox.about(
            self,'Margam','A visual builder for physics-informed neural networks.\n'
            'Baseline, hard Dirichlet, SA-PINN and LRA; scalar problems and steady 2D incompressible flow.\n'
            'Reusable recipes, pointwise networks, optional results and explicit CSV/ParaView export.'))

    def open_manual(self):
        path=Path(__file__).resolve().parents[2]/'build/manual/site/index.html'
        if not path.is_file():
            QMessageBox.information(self,'User manual',
                'The illustrated manual has not been built in this checkout.\n\n'
                'From the repository root, install the optional documentation tools and build once:\n\n'
                'uv pip install --python .venv/bin/python -e ".[docs]"\n'
                '.venv/bin/python -m examples.documentation build\n\n'
                'Then press F1 again. The Markdown guides are also available in docs/.')
            return False
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            QMessageBox.warning(self,'User manual','The browser could not open the manual. Open this file directly:\n'+str(path));return False
        return True

    def update_clipboard_actions(self):
        if not isValid(self) or not hasattr(self,'copy_action') or not isValid(self.scene):return
        selected=any(node.isSelected() for node in self.scene.nodes())
        locked=self.is_running() or self.scene.locked
        self.copy_action.setEnabled(selected)
        self.cut_action.setEnabled(selected and not locked)
        mime=QApplication.clipboard().mimeData()
        self.paste_action.setEnabled(not locked and mime is not None and mime.hasFormat('application/x-margam-model-fragment'))

    def copy_blocks(self):
        identifiers={node.identifier for node in self.scene.nodes() if node.isSelected()}
        if not identifiers:return False
        document=capture_model(self)
        document['nodes']=[n for n in document['nodes'] if n['id'] in identifiers]
        document['wires']=[wire for wire in document['wires'] if wire['source'] in identifiers and wire['target'] in identifiers]
        from .clipboard_files import capture_files,encode_files,MIME,BUNDLE_LIMIT
        try:
            files=capture_files(document,self.project_workspace,locked=self.is_running() or self.scene.locked)
            content=json.dumps(document,allow_nan=False).encode('utf-8')
            if len(content)>MAX_BYTES:raise ValueError('Copied model exceeds 4 MiB.')
            bundle=encode_files(content,files) if files else b''
            if len(bundle)>BUNDLE_LIMIT:raise ValueError('Owned clipboard payload exceeds 24 MiB.')
        except (OSError,ValueError,TypeError) as error:
            self.statusBar().showMessage('Cannot copy blocks: '+str(error));return False
        mime=QMimeData();mime.setData('application/x-margam-model-fragment',content)
        if bundle:mime.setData(MIME,bundle)
        QApplication.clipboard().setMimeData(mime);self._paste_serial=0
        return True

    def cut_blocks(self):
        if self.is_running() or self.scene.locked:return False
        if not self.copy_blocks():return False
        self.scene.delete_selection('Cut blocks');return True

    def paste_blocks(self):
        if self.is_running() or self.scene.locked:return False
        mime=QApplication.clipboard().mimeData()
        if mime is None or not mime.hasFormat('application/x-margam-model-fragment'):return False
        try:
            content=bytes(mime.data('application/x-margam-model-fragment'))
            if len(content)>MAX_BYTES:raise ValueError('Copied model exceeds 4 MiB.')
            data=json.loads(content,object_pairs_hook=unique_keys)
            decode_document(data)
            from .clipboard_files import decode_files,rebase,install,MIME
            files=decode_files(data,content,bytes(mime.data(MIME)) if mime.hasFormat(MIME) else b'')
            data,prefix=rebase(data,files)
            _,records,connections=decode_document(data)
            if not records:return False
        except (ValueError,TypeError,KeyError,RecursionError,UnicodeError,OverflowError) as error:
            self.statusBar().showMessage('Cannot paste blocks: '+str(error));return False
        self._paste_serial+=1
        center=self.view.mapToScene(self.view.viewport().rect().center())+QPointF(20,20)*(self._paste_serial-1)
        origin=QPointF((min(n['position'][0] for n in records)+max(n['position'][0]+(280 if n['kind']=='annotation' else 170) for n in records))/2,
                       (min(n['position'][1] for n in records)+max(n['position'][1]+(150 if n['kind']=='annotation' else 80) for n in records))/2)
        titles={kind:title for title,kind in KINDS.items()};nodes={};staged=Canvas()
        for record in records:
            point=QPointF(*record['position'])+center-origin
            node=Node(titles[record['kind']],'',point.x(),point.y())
            node.title=record['title'];node.settings=deepcopy(record['settings'])
            if node.kind in PARAMETERS:node.settings.setdefault('parameters',parameters_for(node.kind,decode_document(data)[0]))
            staged.addItem(node);nodes[record['id']]=node
        if self.scene.snap_grid:
            anchor=next(iter(nodes.values()));delta=self.scene.snap_point(anchor.pos())-anchor.pos()
            for node in nodes.values():node.setPos(node.pos()+delta)
        for wire in connections:staged.connect_nodes(nodes[wire['source']],nodes[wire['target']],wire['input'])
        wires=list(staged.wires);staged.wires.clear()
        for wire in wires:staged.removeItem(wire)
        for node in nodes.values():staged.removeItem(node)
        def add():
            self.scene.clearSelection()
            for node in nodes.values():self.scene.addItem(node);node.setSelected(True)
            for wire in wires:self.scene.addItem(wire);self.scene.wires.append(wire);wire.update_path()
            self.presentation_changed() if all(n.kind=='annotation' for n in nodes.values()) else self.graph_changed()
        def remove():
            for wire in wires:self.scene.wires.remove(wire);self.scene.removeItem(wire)
            for node in nodes.values():self.scene.removeItem(node)
            self.presentation_changed() if all(n.kind=='annotation' for n in nodes.values()) else self.graph_changed()
        try:install(self.project_workspace,files,prefix)
        except (OSError,ValueError) as error:
            self.statusBar().showMessage('Cannot paste blocks: '+str(error));return False
        self.push_edit('Paste blocks',add,remove)
        self.statusBar().showMessage('Pasted blocks · owned files copied independently' if files else 'Pasted blocks · core blocks still use the current template settings')
        return True

    def update_document_title(self,*args):
        name=Path(self.model_path).name if self.model_path else 'Untitled'
        self.setWindowTitle('Margam · '+name+'[*] · PINN builder')
        self.setWindowModified(not self.undo_stack.isClean())

    def commit_inspector(self):
        focus=QApplication.focusWidget()
        if focus is not None and self.property_scroll.isAncestorOf(focus):focus.clearFocus()

    def confirm_discard(self):
        self.commit_inspector()
        if self.project_workspace.busy:
            self.statusBar().showMessage('Close Jorvik before saving, replacing or closing this project.');return False
        if self.undo_stack.isClean():return True
        answer=QMessageBox.question(self,'Unsaved model',
            'Save changes to the current model before continuing?',
            QMessageBox.StandardButton.Save|QMessageBox.StandardButton.Discard|QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer==QMessageBox.StandardButton.Save:return self.save_model()
        return answer==QMessageBox.StandardButton.Discard

    def request_template(self,heat=False):
        if self.is_running() or self.scene.locked or not self.confirm_discard():return False
        if heat=='flow':self.load_flow_template()
        elif heat:self.load_heat_template()
        else:self.reset_template()
        return True

    def model_dialog_directory(self):
        state=getattr(self,'desktop_state',None)
        saved=state.settings.value('project_directory','') if state is not None else ''
        if saved and Path(saved).is_dir():return Path(saved)
        documents=Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation))
        if (documents/'Margam').is_dir():return documents/'Margam'
        return documents if documents.is_dir() else Path.home()

    def remember_model_directory(self,path):
        state=getattr(self,'desktop_state',None)
        if state is not None:state.settings.setValue('project_directory',str(Path(path).absolute().parent))

    def save_model_as(self):
        if self.is_running() or self.scene.locked:return False
        path,_=QFileDialog.getSaveFileName(self,'Save Margam model',self.model_path or str(self.model_dialog_directory()/'model.margam.json'),
                                         'Margam model (*.margam.json *.json)')
        if not path:return False
        if not path.lower().endswith('.json'):
            path+='.margam.json'
            if Path(path).exists() and QMessageBox.question(self,'Replace model?',
                    'Replace '+Path(path).name+'?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return False
        return self.save_model(path)

    def save_model(self,path=None):
        if self.is_running() or self.scene.locked:return False
        self.commit_inspector()
        path=path or self.model_path
        if not path:return self.save_model_as()
        document=capture_model(self)
        trained={}
        for name in ('_trained_config','_evaluation_config'):
            config=getattr(self,name,None)
            if config is not None:
                portable=self.project_workspace.portable_document(asdict(config))
                trained[name]=replace(config,interior_data=portable['interior_data'],boundary_data=portable['boundary_data'])
        try:self.project_workspace.save(path, lambda target: write_model(target,document))
        except (OSError,ValueError,TypeError) as error:
            QMessageBox.warning(self,'Model could not be saved',str(error));return False
        records={record['id']:record for record in document['nodes']}
        for node in self.scene.nodes():node.settings=deepcopy(records[node.identifier]['settings'])
        self.config.interior_data=deepcopy(document['config']['interior_data'])
        self.config.boundary_data=deepcopy(document['config']['boundary_data'])
        self.config=self.project_workspace.resolve_config(self.config)
        for name,config in trained.items():setattr(self,name,self.project_workspace.resolve_config(config))
        self.model_path=str(Path(path).absolute())
        self.undo_stack.setClean();self._history_epoch+=1;self.update_document_title()
        self.remember_model_directory(path)
        self.remember_recent_model(path)
        self.statusBar().showMessage('Saved model · '+Path(path).name)
        return True

    def open_model(self):
        if self.is_running() or self.scene.locked:return False
        path,_=QFileDialog.getOpenFileName(self,'Open Margam model',str(Path(self.model_path).parent) if self.model_path else str(self.model_dialog_directory()),
                                         'Margam model (*.margam.json *.json)')
        return self.load_model(path) if path else False

    def load_model(self,path):
        if self.is_running() or self.scene.locked:return False
        try:read_model(path)
        except (OSError,ValueError,TypeError,KeyError,RecursionError) as error:
            QMessageBox.warning(self,'Model could not be opened',str(error));return False
        if not self.confirm_discard():return False
        try:
            result=self.replace_model(read_model(path),path)
            if result:self.remember_recent_model(path)
            return result
        except (OSError,ValueError,TypeError,KeyError,RecursionError) as error:
            QMessageBox.warning(self,'Model could not be opened',str(error));return False

    def replace_model(self,data,path=None,workspace=None):
        config,records,connections=decode_document(data)
        self._evaluation_model=None;self._evaluation_checkpoint=None;self._evaluation_config=None
        staged=Canvas();nodes={}
        titles={kind:title for title,kind in KINDS.items()}
        for record in records:
            node=Node(titles[record['kind']],'',*record['position'])
            node.identifier=record['id'];node.title=record['title'];node.settings=deepcopy(record['settings'])
            if node.kind in PARAMETERS:node.settings.setdefault('parameters',parameters_for(node.kind,config))
            staged.addItem(node);nodes[node.identifier]=node
        for wire in connections:staged.connect_nodes(nodes[wire['source']],nodes[wire['target']],wire['input'])
        if self.quick_insert is not None:self.quick_insert.reject()
        self._resetting=True;self.scene.blockSignals(True)
        try:
            self.clear_run_data();self.output_views.sync([]);self.close_rectangle_previews()
            self.scene.cancel_wire();self.undo_stack.clear()
            self.scene.wires.clear();self.scene.clear();self.config=config
            for wire in staged.wires:staged.removeItem(wire)
            for node in nodes.values():staged.removeItem(node);self.scene.addItem(node)
            self.scene.wires=list(staged.wires);staged.wires.clear()
            for wire in self.scene.wires:self.scene.addItem(wire);wire.update_path()
        finally:
            self.scene.blockSignals(False);self._resetting=False
        self.project_workspace.close()
        self.project_workspace = workspace or ProjectWorkspace(path)
        self.config=self.project_workspace.resolve_config(self.config,create=False)
        self.model_path=str(Path(path).absolute()) if path else None;self._history_epoch+=1
        self.settings_changed();self.selection_changed();self.fit_model()
        self.undo_stack.setClean();self.update_document_title();self.update_history_actions()
        if path:self.remember_model_directory(path)
        self.statusBar().showMessage('Opened model · validate before training')
        return True

    def update_run_actions(self):
        if not hasattr(self,'save_run_action'):return
        locked=self.is_running() or self.scene.locked
        if hasattr(self,'force_stop_action'):self.force_stop_action.setEnabled((self.worker is not None and hasattr(self.worker,'force_stop')) or (bool(getattr(getattr(self,'study_execution_dialog',None),'active',False)) or bool(getattr(getattr(self,'resource_probe_dialog',None),'active',False))))
        self.open_run_action.setEnabled(not locked)
        self.save_run_action.setEnabled(not locked and self.result is not None)
        self.resume_action.setEnabled(not locked and (self.loaded_checkpoint is not None or self.last_run is not None and self.last_run.model is not None))

    def save_current_run(self,path=None):
        if self.is_running() or self.scene.locked or self.result is None:return False
        if path is None:
            path,_=QFileDialog.getSaveFileName(self,'Save run and checkpoint','run.margam-run.pt','Margam run (*.margam-run.pt)')
            if path and not path.lower().endswith('.pt'):
                path+='.margam-run.pt'
                if Path(path).exists() and QMessageBox.question(self,'Replace saved run?','Replace '+Path(path).name+'?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return False
        if not path:return False
        try:save_run(path,capture_run(self))
        except Exception as error:QMessageBox.warning(self,'Run could not be saved',str(error));return False
        self.statusBar().showMessage('Saved run and method checkpoint · '+Path(path).name)
        return True

    def export_diagram_image(self,path=None,scale=2):
        import os
        from tempfile import NamedTemporaryFile
        from PySide6.QtCore import QRectF, QSize
        from PySide6.QtGui import QImage
        if not self.scene.items():
            self.statusBar().showMessage('Add at least one block before exporting a diagram image.')
            return False
        if path is None:
            path,_=QFileDialog.getSaveFileName(
                self,
                'Export diagram image',
                str(self.model_dialog_directory()/'diagram.png'),
                'PNG image (*.png);;SVG vector diagram (*.svg)',
            )
            if not path:return False
        target=Path(path)
        if target.suffix.lower() not in ('.png','.svg'):
            target=target.with_suffix(target.suffix+'.png' if target.suffix else '.png')
        bounds=self.scene.itemsBoundingRect().adjusted(-24,-24,24,24)
        if bounds.width()<=0 or bounds.height()<=0:return False
        target.parent.mkdir(parents=True,exist_ok=True)
        selected=list(self.scene.selectedItems())
        self.scene.blockSignals(True)
        try:
            self.scene.clearSelection()
            with NamedTemporaryFile(dir=target.parent,suffix=target.suffix.lower(),delete=False) as handle:
                temp=Path(handle.name)
            try:
                if target.suffix.lower()=='.svg':
                    from PySide6.QtSvg import QSvgGenerator
                    w=max(1,int(round(bounds.width())))
                    h=max(1,int(round(bounds.height())))
                    generator=QSvgGenerator()
                    generator.setFileName(str(temp))
                    generator.setSize(QSize(w,h))
                    generator.setViewBox(QRectF(0,0,w,h))
                    generator.setTitle(self.windowTitle())
                    painter=QPainter(generator)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    painter.fillRect(QRectF(0,0,w,h),QColor(colors()['canvas']))
                    self.scene.render(painter,QRectF(0,0,w,h),bounds)
                    painter.end()
                else:
                    w=max(1,int(round(bounds.width()*scale)))
                    h=max(1,int(round(bounds.height()*scale)))
                    image=QImage(w,h,QImage.Format.Format_ARGB32_Premultiplied)
                    image.fill(QColor(colors()['canvas']))
                    painter=QPainter(image)
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
                    self.scene.render(painter,QRectF(0,0,w,h),bounds)
                    painter.end()
                    if not image.save(str(temp),'PNG'):
                        raise OSError('Could not encode PNG diagram image.')
                os.replace(temp,target)
            except Exception:
                temp.unlink(missing_ok=True)
                raise
        except Exception as error:
            QMessageBox.warning(self,'Diagram could not be exported',str(error))
            return False
        finally:
            self.scene.clearSelection()
            for item in selected:
                if isValid(item) and item.scene() is self.scene:item.setSelected(True)
            self.scene.blockSignals(False)
        self.statusBar().showMessage('Exported diagram image · '+target.name)
        return True

    def open_saved_run(self,path=None):
        if self.is_running() or self.scene.locked:return False
        if path is None:path,_=QFileDialog.getOpenFileName(self,'Open saved run','','Margam run (*.margam-run.pt)')
        if not path:return False
        try:data=load_run(path)
        except Exception as error:QMessageBox.warning(self,'Run could not be opened',str(error));return False
        if not self.confirm_discard():return False
        from .run_document import archive_workspace
        workspace=None
        try:
            workspace=archive_workspace(data)
            resolved=workspace.resolve_config(decode_document(data['model'])[0])
            self.replace_model(data['model'],workspace=workspace)
            self.config=resolved
        except Exception as error:
            if workspace is not None:workspace.close()
            QMessageBox.warning(self,'Run could not be opened',str(error));return False
        self.result=deepcopy(data['result']);self.result['config']=self.config
        self._trained_config=deepcopy(self.config)
        for output in self.result['outputs'].values():output['config']=self.config
        self.monitor_records=deepcopy(data['monitors']);self.loaded_checkpoint=data['checkpoint']
        self.active_output_ids=set(self.result['outputs'])|set(self.monitor_records)
        self.refresh_result_status('complete')
        self.progress_bar.setValue(self.result['steps']);self.update_run_actions()
        self.statusBar().showMessage('Opened saved run · views stay closed until requested')
        return True

    def resume_training(self,additional=None):
        if self.is_running() or self.scene.locked:return False
        checkpoint=self.last_run.model.training_state() if self.last_run is not None and self.last_run.model is not None else self.loaded_checkpoint
        if checkpoint is None or checkpoint['iter']>=100000:return False
        if checkpoint.get('dsgnar',{}).get('converged',False):
            self.statusBar().showMessage('DSGNAR minimum radius reached; start a new run to change its stopping settings.');return False
        if additional is None:
            additional,accepted=QInputDialog.getInt(self,'Resume checkpoint','Additional attempts' if self.config.method=='dsgnar' else 'Additional updates',1000,1,100000-checkpoint['iter'])
            if not accepted:return False
        if type(additional) is not int or not 1<=additional<=100000-checkpoint['iter']:return False
        self.change('iterations',checkpoint['iter']+additional)
        return self.start_training(checkpoint=checkpoint)

    def show_settings_search(self):
        from .settings_search import SettingsSearch
        dialog=getattr(self,'settings_search_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=SettingsSearch(self);self.settings_search_dialog=dialog
        dialog.refresh();dialog.show();dialog.raise_();dialog.search.setFocus();dialog.search.selectAll();return dialog

    def locate_block(self,identifier):
        node=next((n for n in self.scene.nodes() if n.identifier==identifier),None)
        if node is None:return False
        self.scene.clearSelection();node.setSelected(True);self.view.centerOn(node)
        self.properties_dock.show();return True

    def show_history_comparison(self):
        from .history_comparison import HistoryComparison
        dialog=getattr(self,'history_comparison_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=HistoryComparison(self);self.history_comparison_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_run_comparison(self):
        from .run_comparison import RunComparison
        dialog=getattr(self,'run_comparison_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=RunComparison(self,extra_runs=True);self.run_comparison_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_model_comparison(self):
        from .model_comparison import ModelComparison
        dialog=getattr(self,'model_comparison_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=ModelComparison(self);self.model_comparison_dialog=dialog
        dialog.refresh();dialog.show();dialog.raise_()
        return dialog

    def show_model_search(self):
        from .model_search import ModelSearch
        dialog=getattr(self,'model_search_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=ModelSearch(self);self.model_search_dialog=dialog
        dialog.refresh();dialog.show();dialog.raise_();dialog.activateWindow()
        dialog.search.setFocus();dialog.search.selectAll()
        return dialog

    def setup_layout_menu(self):
        menu=self.menuBar().addMenu('Format')
        self.layout_actions={}
        for key,label in [('left','Align left'),('center','Align horizontal centres'),('right','Align right'),('top','Align top'),('middle','Align vertical centres'),('bottom','Align bottom'),('horizontal','Distribute horizontally'),('vertical','Distribute vertically'),('auto','Auto arrange model')]:
            if key in ('horizontal','auto'):menu.addSeparator()
            action=menu.addAction(label)
            action.triggered.connect(lambda checked=False,k=key:self.arrange_blocks(k))
            self.layout_actions[key]=action
        action=self.layout_actions['auto'];action.setShortcut('Ctrl+Shift+A')
        action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.view.addAction(action)
        menu.aboutToShow.connect(self.update_layout_actions)
        self.scene.selectionChanged.connect(self.update_layout_actions)
        self.update_layout_actions()

    def update_layout_actions(self):
        if not hasattr(self,'layout_actions') or not isValid(self.scene):return
        count=sum(isinstance(item,Node) for item in self.scene.selectedItems())
        if hasattr(self,'fit_selection_action'):self.fit_selection_action.setEnabled(count>0)
        locked=self.is_running() or self.scene.locked
        for key,action in self.layout_actions.items():
            minimum=3 if key in ('horizontal','vertical') else 2
            action.setEnabled(not locked and (sum(n.kind!='annotation' for n in self.scene.nodes())>=2 if key=='auto' else count>=minimum))

    def arrange_blocks(self,operation):
        if self.is_running() or self.scene.locked:return False
        from .diagram_layout import positions
        nodes=[n for n in self.scene.nodes() if n.kind!='annotation'] if operation=='auto' else [n for n in self.scene.selectedItems() if isinstance(n,Node)]
        proposed=positions(nodes,self.scene.wires,operation)
        moves=[(n,QPointF(n.pos()),QPointF(*xy)) for n,xy in proposed.items() if QPointF(*xy)!=n.pos()]
        if not moves:return False
        def place(new):
            for node,old,target in moves:node.setPos(target if new else old)
        self.push_edit('Arrange blocks',lambda:place(True),lambda:place(False))
        self.statusBar().showMessage('Diagram arranged · Undo restores previous positions')
        return True

    def push_edit(self,text,redo,undo,merge_key=None):
        if self.is_running() or self.scene.locked or self._history_replaying:return
        if self._resetting:redo();return
        key=(self._history_epoch,merge_key) if merge_key is not None else None
        from .dataset_cleanup import current_references
        try:refs=current_references(self)
        except (ValueError,OSError):refs=None
        self.undo_stack.push(EditCommand(text,redo,undo,self.selection_changed,key,refs,lambda:current_references(self)))

    def update_history_actions(self,*args):
        locked=self.is_running() or self.scene.locked
        self.undo_action.setEnabled(not locked and self.undo_stack.canUndo())
        self.redo_action.setEnabled(not locked and self.undo_stack.canRedo())
        self.undo_action.setText('Undo '+self.undo_stack.undoText() if self.undo_stack.canUndo() else 'Undo')
        self.redo_action.setText('Redo '+self.undo_stack.redoText() if self.undo_stack.canRedo() else 'Redo')

    def undo_edit(self):
        if self.is_running() or self.scene.locked:return
        self.scene.cancel_wire()
        if self.quick_insert is not None:self.quick_insert.reject()
        self._history_replaying=True
        try:self.undo_stack.undo()
        finally:self._history_replaying=False

    def redo_edit(self):
        if self.is_running() or self.scene.locked:return
        self.scene.cancel_wire()
        if self.quick_insert is not None:self.quick_insert.reject()
        self._history_replaying=True
        try:self.undo_stack.redo()
        finally:self._history_replaying=False

    def select_all_blocks(self):
        self.view.setFocus()
        for node in self.scene.nodes():node.setSelected(True)

    def reset_panel_layout(self):
        messages_hidden=self.messages_dock.isHidden()
        for dock,area in [(self.library_dock,Qt.DockWidgetArea.LeftDockWidgetArea),
                          (self.properties_dock,Qt.DockWidgetArea.RightDockWidgetArea),
                          (self.messages_dock,Qt.DockWidgetArea.BottomDockWidgetArea)]:
            dock.setFloating(False);self.addDockWidget(area,dock);dock.show()
        if messages_hidden:self.messages_dock.hide()
        first_output=None
        for dock,_ in self.output_views.entries.values():
            hidden=dock.isHidden()
            dock.setFloating(False)
            self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea,dock)
            if first_output is not None:self.tabifyDockWidget(first_output,dock)
            else:first_output=dock
            if hidden:dock.hide()
        self.resizeDocks([self.library_dock,self.properties_dock],[240,310],Qt.Orientation.Horizontal)

    def export_block_data(self,node,path=None):
        if self.is_running() or self.scene.locked or self.project_workspace.busy or not isValid(node) or node.scene() is not self.scene or not output_enabled(node):return False
        data=(self.result or {}).get('outputs',{}).get(node.identifier)
        if data is None:
            self.statusBar().showMessage('Connect this export block and train before exporting.');return False
        paraview=node.kind=='paraview'
        transient=paraview and data['config'].is_time_dependent
        point_cloud=paraview and (data['config'].has_obstacle or 'evaluation' in data) and not transient
        extension='.pvd' if transient else '.vtu' if point_cloud else '.vti' if paraview else '.csv'
        label='ParaView predictions' if paraview else 'CSV predictions'
        if path is None:
            path,_=QFileDialog.getSaveFileName(self,'Export '+label,'prediction'+extension,'ParaView time series (*.pvd)' if transient else 'VTK point cloud (*.vtu)' if point_cloud else 'VTK ImageData (*.vti)' if paraview else 'CSV (*.csv)')
            if path and not path.lower().endswith(extension):
                path+=extension
                if Path(path).exists() and QMessageBox.question(self,'Replace export?','Replace '+Path(path).name+'?',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,QMessageBox.StandardButton.No)!=QMessageBox.StandardButton.Yes:return False
        if not path:return False
        try:
            from ..components.output_export import export_data
            export_data(path,data,'paraview' if paraview else 'export')
        except (OSError,ValueError,KeyError) as error:QMessageBox.warning(self,'Predictions could not be exported',str(error));return False
        self.statusBar().showMessage('Exported '+label+' · '+Path(path).name);return True

    def show_sample_points(self,node):
        if not isValid(self) or not isValid(node) or node.scene() is not self.scene or node.kind not in ('rar','importance'):return None
        from .sample_points import SamplePointsDialog
        dialog=self.sample_point_dialogs.get(node.identifier)
        if dialog is None or not isValid(dialog):
            dialog=SamplePointsDialog(self,node.identifier);self.sample_point_dialogs[node.identifier]=dialog
        dialog.refresh();dialog.show();dialog.raise_()
        return dialog

    def show_error_norms(self,node):
        if not isValid(self) or not isValid(node) or node.scene() is not self.scene or node.kind!='comparison' or not output_enabled(node):return None
        from .error_norms import ErrorNormsDialog
        dialog=self.error_norm_dialogs.get(node.identifier)
        if dialog is None or not isValid(dialog):
            dialog=ErrorNormsDialog(self,node.identifier);self.error_norm_dialogs[node.identifier]=dialog
        dialog.refresh();dialog.show();dialog.raise_()
        return dialog

    def open_selected_output(self):
        nodes=[node for node in self.scene.nodes() if node.isSelected()]
        if len(nodes)==1:self.open_block(nodes[0])

    def open_block(self,node):
        if not isValid(node) or node.scene() is not self.scene:return
        if node.kind=='jorvik_geometry':return self.edit_jorvik(node)
        if node.kind in COMPACT_RECIPES:return self.expand_recipe(node)
        if node.kind in ('export','paraview'):return self.export_block_data(node)
        if node.kind in OUTPUT_KINDS:
            if not output_enabled(node):
                self.statusBar().showMessage('This output is disabled. Enable it in Properties or its context menu.');return
            return self.output_views.open(node)
        self.properties_dock.show()
        self.properties_dock.raise_()

    def create_block_menu(self, node):
        """Only existing block-specific actions; no universal plot capability."""
        menu=QMenu(self)
        menu.addAction('Properties').triggered.connect(lambda:self.show_block_properties(node))
        label_action=menu.addAction('Rename block…');label_action.setEnabled(not self.is_running() and not self.scene.locked)
        label_action.triggered.connect(lambda:self.request_block_label(node))
        if node.kind in ('rar','importance'):menu.addAction('Inspect retained PDE points…').triggered.connect(lambda:self.show_sample_points(node))
        if node.kind in OUTPUT_KINDS:
            enabled=menu.addAction('Output enabled');enabled.setCheckable(True);enabled.setChecked(output_enabled(node))
            enabled.setEnabled(not self.is_running() and not self.scene.locked)
            enabled.toggled.connect(lambda value:self.set_output_enabled(node,value))
        if node.kind=='comparison':
            action=menu.addAction('Error norms…');action.setEnabled(output_enabled(node));action.triggered.connect(lambda:self.show_error_norms(node))
        if node.kind in ('inverse_recipe','inverse_method','inverse_pde'):
            menu.addAction('Learned coefficients…').triggered.connect(self.show_inverse_parameters)
        if node.kind=='jorvik_geometry':
            for label,callback in [('Edit in Jorvik',self.edit_jorvik),('Update from Jorvik',self.update_jorvik)]:
                action=menu.addAction(label);action.setEnabled(not self.is_running() and not self.scene.locked);action.triggered.connect(lambda checked=False,fn=callback:fn(node))
        busy=self.is_running() or self.scene.locked or self.project_workspace.busy
        if node.kind in ('solution','comparison','export','paraview'):
            action=menu.addAction('Evaluate requested outputs');action.setEnabled(not busy and output_enabled(node));action.triggered.connect(self.evaluate_trained_outputs)
        if node.kind in COMPACT_RECIPES:
            action=menu.addAction('Expand into components');action.setEnabled(not busy)
            action.triggered.connect(lambda:self.expand_recipe(node))
        elif node.kind in TRAINER_RECIPES:
            recipe=TRAINER_RECIPES[node.kind]
            action=menu.addAction('Collapse as '+recipe.NAME);action.setEnabled(not busy and self.config_for_node(node).method==recipe.DEFAULTS['method'])
            action.triggered.connect(lambda:self.collapse_recipe(node))
        if node.kind=='domain' and self.config_for_node(node).shape=='Rectangle':
            menu.addSeparator()
            menu.addAction('Preview geometry').triggered.connect(lambda:self.open_rectangle_preview(node,False))
            menu.addAction('Preview samples').triggered.connect(lambda:self.open_rectangle_preview(node,True))
        elif node.kind in OUTPUT_KINDS:
            label={'monitor':'Open monitor','solution':'Open plot','comparison':'Open comparison','export':'Export CSV…','paraview':'Export ParaView…'}[node.kind]
            action=menu.addAction(label);action.setEnabled(output_enabled(node) and (node.kind not in ('export','paraview') or not busy));action.triggered.connect(lambda:self.open_block(node))
            if node.kind in ('solution','comparison'):
                explorer=menu.addAction('Open in Solution Explorer…')
                explorer.setEnabled(output_enabled(node))
                explorer.triggered.connect(lambda checked=False,n=node:self.show_solution_explorer(preferred_id=n.identifier))
        if node.kind in ('sa_recipe','sa_method'):
            summary=menu.addAction('Adaptive weight summary')
            summary.setEnabled(not busy and self.result is not None)
            summary.triggered.connect(self.show_adaptive_summary)
        if node.kind in ('dsgnar_recipe','dsgnar_method'):
            action=menu.addAction('Step diagnostics');action.triggered.connect(self.show_dsgnar_summary)
        if node.kind in ('fbpinn_recipe','fbpinn_method'):
            action=menu.addAction('Subdomain diagnostics');action.triggered.connect(self.show_fbpinn_summary)
        if node.kind in ('rba_recipe','rba_method'):
            action=menu.addAction('Attention statistics');action.triggered.connect(self.show_rba_summary)
        if node.kind in ('scale_recipe','scale_method'):
            action=menu.addAction('Scale correction diagnostics');action.triggered.connect(self.show_scale_summary)
        if node.kind in ('expert_recipe','expert_method'):
            summary=menu.addAction('Expert training summary');summary.setEnabled(not busy and self.result is not None)
            summary.triggered.connect(self.show_expert_summary)
        if node.kind in ('lra_recipe','lra_method'):
            summary=menu.addAction('LRA loss-weight summary');summary.setEnabled(not busy and self.result is not None)
            summary.triggered.connect(self.show_lra_summary)
        menu.addSeparator()
        remove=menu.addAction('Delete block')
        remove.setEnabled(not busy)
        remove.triggered.connect(lambda:self.delete_block(node))
        menu.addSeparator()
        menu.addAction(self.copy_action);menu.addAction(self.cut_action);menu.addAction(self.paste_action)
        menu.addAction(self.undo_action);menu.addAction(self.redo_action)
        menu.addAction('Help').triggered.connect(lambda:self.block_help(node))
        return menu

    def adaptive_summary(self):
        if self.last_run is not None and self.last_run.model is not None and hasattr(self.last_run.model,'adaptive_summary'):return self.last_run.model.adaptive_summary()
        if self.loaded_checkpoint and 'adaptive' in self.loaded_checkpoint:
            return {name:dict(minimum=w.min().item(),mean=w.mean().item(),maximum=w.max().item()) for name,w in self.loaded_checkpoint['adaptive']['weights'].items()}
        return {}

    def show_adaptive_summary(self):
        summary=self.adaptive_summary()
        text='Per-point λ values; the loss mask is λ².\n\n'+'\n'.join(f'{name}: min {v["minimum"]:.5g}, mean {v["mean"]:.5g}, max {v["maximum"]:.5g}' for name,v in summary.items())
        QMessageBox.information(self,'Adaptive weight summary',text if summary else 'Train the self-adaptive recipe first.')

    def lra_summary(self):
        if self.last_run is not None and self.last_run.model is not None and hasattr(self.last_run.model,'balancing_summary'):return self.last_run.model.balancing_summary()
        if self.loaded_checkpoint and 'lra' in self.loaded_checkpoint:
            state=self.loaded_checkpoint['lra'];latest=state['history'][-1] if state['history'] else None
            return dict(step=latest['step'] if latest else None,pde_max=latest['pde_max'] if latest else None,
                        terms={name:dict(coefficient=value,effective_weight=value*state['settings']['global_weights'].get(name,1.),mean_gradient=latest['means'][name] if latest else None) for name,value in state['weights'].items()})
        return {}

    def show_scale_summary(self):
        model=self.last_run.model if self.last_run is not None else None
        summary=model.scale_summary() if model is not None and hasattr(model,'scale_summary') else self.loaded_checkpoint.get('scale',{}).get('diagnostics',[])[-1] if self.loaded_checkpoint and self.loaded_checkpoint.get('scale',{}).get('diagnostics') else None
        text='Scale-PINN · corrected training loss and original physical PDE are distinct.\n'
        if summary and summary['physical_pde'] is not None:text+=f"Update {summary['step']}\nPhysical PDE MSE: {summary['physical_pde']:.6g}\nCorrected PDE MSE: {summary['corrected_pde']:.6g}\nCorrection RMS: {summary['correction_rms']:.6g}"
        else:text+='Train a Scale recipe first.'
        QMessageBox.information(self,'Scale correction diagnostics',text)

    def expert_summary(self):
        model=self.last_run.model if self.last_run is not None else None
        if model is not None and not getattr(self.last_run,'evaluation_only',False) and hasattr(model,'expert_summary'):return model.expert_summary()
        checkpoint=self.loaded_checkpoint
        if checkpoint and 'expert' in checkpoint:
            summary=dict(step=checkpoint['iter'],coefficients=checkpoint['expert']['coefficients'],learning_rate=checkpoint['optimiser']['param_groups'][0]['lr'],minimum_causal_weight=checkpoint['expert'].get('minimum_causal_weight'))
            if 'marching' in checkpoint:
                index=len(checkpoint['marching']['completed']);options=self.config.expert_settings
                summary.update(window=index+1,windows=options['windows'],window_step=checkpoint['iter']-index*options['window_steps'])
            return summary
        return None

    def show_expert_summary(self):
        summary=self.expert_summary()
        mode=self.config.expert_settings['balance_mode']
        text='Expert’s Guide v1 · '+('NTK diagonal-trace' if mode=='ntk' else 'sum-gradient-norm')+' balancing\n'
        if summary and 'window' in summary:text+=f"Time window {summary['window']}/{summary['windows']} · local update {summary['window_step']}\n"
        if summary:
            text+=f"Update {summary['step']} · Adam rate {summary['learning_rate']:.6g}\n"
            text+='\n'.join(f'{name}: {value:.6g}' for name,value in summary['coefficients'].items())
            if summary['minimum_causal_weight'] is not None:text+=f"\nMinimum causal weight: {summary['minimum_causal_weight']:.6g}"
        else:text+='Train an Expert recipe first.'
        QMessageBox.information(self,'Expert training summary',text)

    def show_lra_summary(self):
        summary=self.lra_summary()
        text='LRA scalar loss coefficients; Adam base learning rate is unchanged.\n\n'
        if summary:
            text+=f"Last balance before update {summary['step']}\n"+'\n'.join(f"{name}: coefficient {values['coefficient']:.6g}, effective weight {values['effective_weight']:.6g}" for name,values in summary['terms'].items())
        else:text+='Train the LRA recipe first.'
        QMessageBox.information(self,'LRA loss-weight summary',text)

    def show_block_menu(self, node, position):
        selected=[n for n in self.scene.nodes() if n.isSelected()]
        menu=self.create_group_menu() if len(selected)>1 and node in selected else self.create_block_menu(node)
        menu.exec(position)
        menu.deleteLater()

    def create_wire_menu(self, wire):
        menu=QMenu(self)
        if wire.source is not None and wire.source.parentItem() is not None:
            source_id=wire.source.parentItem().identifier
            menu.addAction('Select source').triggered.connect(lambda:self.locate_block(source_id))
        if wire.target is not None and wire.target.parentItem() is not None:
            target_id=wire.target.parentItem().identifier
            menu.addAction('Select destination').triggered.connect(lambda:self.locate_block(target_id))
        menu.addSeparator()
        busy=self.is_running() or self.scene.locked or self.project_workspace.busy
        remove=menu.addAction('Delete connection')
        remove.setEnabled(not busy)
        remove.triggered.connect(lambda:self.delete_wire(wire))
        return menu

    def show_wire_menu(self, wire, position):
        menu=self.create_wire_menu(wire)
        menu.exec(position)
        menu.deleteLater()

    def delete_wire(self, wire):
        if self.is_running() or self.scene.locked or self.project_workspace.busy or not isValid(wire) or wire.scene() is not self.scene:
            return False
        self.scene.clearSelection();wire.setSelected(True)
        self.scene.delete_selection('Delete connection')
        return True

    def show_block_properties(self, node):
        if not isValid(node) or node.scene() is not self.scene:return
        self.scene.clearSelection();node.setSelected(True)
        self.properties_dock.show();self.properties_dock.raise_()

    def delete_block(self, node):
        if self.is_running() or not isValid(node) or node.scene() is not self.scene:return
        self.scene.clearSelection();node.setSelected(True)
        self.delete_selected()

    def block_help(self, node):
        text=describe_block(node.kind)
        return show_information(self,node.title,text)

    def open_rectangle_preview(self, node, show_samples):
        if not isValid(node) or node.scene() is not self.scene or node.kind!='domain' or self.config_for_node(node).shape!='Rectangle':
            return
        key=(node.identifier,show_samples)
        if key not in self.rectangle_previews:
            title='Rectangle · samples' if show_samples else 'Rectangle · geometry'
            view=RectanglePreview(self.config_for_node(node),show_samples)
            dock=self.dock(title,view,Qt.DockWidgetArea.BottomDockWidgetArea)
            dock.setObjectName('rectangle-'+node.identifier+('-samples' if show_samples else '-geometry'))
            dock.setFloating(True);dock.resize(660,420)
            self.rectangle_previews[key]=(dock,view)
        dock,_=self.rectangle_previews[key]
        dock.show();dock.raise_()
        return dock

    def close_rectangle_previews(self):
        for dock,_ in self.rectangle_previews.values():
            dock.close();self.removeDockWidget(dock);dock.deleteLater()
        self.rectangle_previews.clear()

    def sync_rectangle_previews(self):
        owners={n.identifier:n for n in self.scene.nodes() if n.kind=='domain'}
        for key in list(self.rectangle_previews):
            if key[0] not in owners or self.config_for_node(owners[key[0]]).shape!='Rectangle':
                dock,_=self.rectangle_previews.pop(key)
                dock.close();self.removeDockWidget(dock);dock.deleteLater()


    def rename_output(self,node,name):
        return self.rename_block(node,name)

    def set_output_enabled(self,node,value):
        if type(value) is not bool or not isValid(node) or node.scene() is not self.scene or node.kind not in OUTPUT_KINDS or self.is_running() or self.scene.locked:return False
        if output_enabled(node)==value:return False
        self.change_output(node,'enabled',value)
        return True

    def change_output(self,node,key,value,edit_token=None):
        if key=='enabled' and (type(value) is not bool or not isValid(node) or node.scene() is not self.scene or node.kind not in OUTPUT_KINDS or self.is_running() or self.scene.locked):return
        existed=key in node.settings;old=deepcopy(node.settings.get(key))
        if key in ('source_data','reference_data'):
            old=self.project_workspace.portable_document(old);value=self.project_workspace.portable_document(value)
        if existed and old==value:return
        value=deepcopy(value)
        def apply(number,present=True):
            if present:node.settings[key]=deepcopy(number)
            else:node.settings.pop(key,None)
            if key=='history_limit':
                records=self.monitor_records.get(node.identifier,[])
                del records[:-number]
                self.output_views.refresh(node)
            else:self.graph_changed()
            if key=='enabled':self.selection_changed()
        merge=(node.identifier,key,edit_token) if edit_token is not None else None
        self.push_edit('Change output '+key.replace('_',' '),lambda:apply(value),lambda:apply(old,existed),merge)


    def dock(self,title,widget,area):
        dock=QDockWidget(title,self);dock.setObjectName(title)
        dock.setWidget(widget);self.addDockWidget(area,dock)
        return dock

    def fit_model(self):
        if not isValid(self) or not isValid(self.view) or not isValid(self.scene):return
        self.view.fit_model()

    def fit_selection(self):
        return self.view.fit_items([n for n in self.scene.selectedItems() if isinstance(n,Node)])

    def make_node(self,title,detail,x,y):
        node=Node(title,detail,x,y)
        if node.kind in PARAMETERS:node.settings['parameters']=parameters_for(node.kind,self.config)
        self.scene.addItem(node);return node

    def populate_template(self):
        definitions=[('Rectangle','Unit square',0,160),('Interior sampler','PDE points',240,40),
                     ('Boundary points','Named sides',240,270),('PDE residual','Poisson',480,40),
                     ('Boundary condition','Side conditions',480,270),('Neural network','Fully connected',480,440),
                     ('PINN method','Baseline PINN',730,160)]
        nodes=[self.make_node(*d) for d in definitions]
        for a,b in [(0,1),(0,2),(1,3),(2,4),(3,6),(4,6),(5,6)]:self.scene.connect_nodes(nodes[a],nodes[b])
        self.scene.connect_nodes(nodes[2],nodes[3],'boundary_points')
        self.refresh_descriptions()
        nodes[0].setSelected(True)

    def reset_template(self):
        if self.is_running():return
        if self.quick_insert is not None:self.quick_insert.reject()
        self._resetting=True
        self.undo_stack.clear()
        self.output_views.sync([])
        self.close_rectangle_previews()
        self.scene.wires.clear();self.scene.pending=None;self.scene.clear()
        self.config=PoissonConfig()
        self.populate_template();self.settings_changed();self.fit_model()
        self.log.appendPlainText('Loaded the rectangle Poisson template.')
        self._resetting=False
        self.project_workspace.close()
        self.project_workspace = ProjectWorkspace()
        self.model_path=None;self.undo_stack.setClean();self.update_document_title()
        self.update_history_actions()

    def load_heat_template(self):
        if self.is_running():return
        self.reset_template()
        self._resetting=True
        self.config=heat_demo_config()
        for node in self.scene.nodes():
            if node.kind in PARAMETERS:node.settings['parameters']=parameters_for(node.kind,self.config)
        self.settings_changed()
        method=next(n for n in self.scene.nodes() if n.kind=='method')
        outputs=[]
        for title,position in [('Training Monitor',(1000,0)),('Solution Plot',(1000,180)),('Comparison',(1000,360))]:
            node=self.add_node(title);node.setPos(*position)
            self.scene.connect_nodes(method,node)
            outputs.append(node)
        reference=self.add_node('Reference');reference.setPos(730,470)
        self.scene.connect_nodes(reference,outputs[-1])
        self.scene.clearSelection();method.setSelected(True)
        self.validate_model();self.fit_model()
        self._resetting=False
        self.undo_stack.clear();self.undo_stack.setClean();self.update_document_title();self.update_history_actions()
        self.statusBar().showMessage('Heat demo ready · Train PINN, then open monitor, prediction or comparison blocks')
        self.log.appendPlainText('Loaded steady heat demo: unit conductivity, constant source 2, zero edge temperature. Explicit series reference and output blocks are connected; views remain closed until requested.')

    def load_flow_template(self):
        if self.is_running():return
        self.reset_template();self._resetting=True;self.config=flow_demo_config()
        for node in self.scene.nodes():
            if node.kind in PARAMETERS:node.settings['parameters']=parameters_for(node.kind,self.config)
        self.settings_changed()
        method=next(node for node in self.scene.nodes() if node.kind=='method');comparison=None
        output_titles=('Training Monitor','Solution Plot','Comparison','CSV Export')
        for index,title in enumerate(output_titles):
            node=self.add_node(title);node.setPos(1000,index*150);self.scene.connect_nodes(method,node)
            if node.kind=='comparison':comparison=node
        reference=self.add_node('Reference');reference.setPos(730,500);self.scene.connect_nodes(reference,comparison)
        self.scene.clearSelection();method.setSelected(True)
        self._resetting=False;self.undo_stack.clear();self.undo_stack.setClean()
        self.validate_model();self.fit_model();self.update_document_title()
        self.statusBar().showMessage('Steady incompressible Couette demo · u, v, p · explicit reference and pressure gauge · views stay closed')

    def request_example(self,identifier):
        if self.is_running() or self.scene.locked or not self.confirm_discard():return False
        self.load_example(identifier);return True

    def load_example(self,identifier):
        config=example_config(identifier);example=EXAMPLE_PROBLEMS[identifier]
        if self.is_running() or self.scene.locked:return False
        self.reset_template();self._resetting=True;self.config=config
        old=next(n for n in self.scene.nodes() if n.kind=='pde')
        interior=next(n for n in self.scene.nodes() if n.kind=='interior')
        method=next(n for n in self.scene.nodes() if n.kind=='method')
        for wire in list(self.scene.wires):
            if wire.source.parentItem() is old or wire.target.parentItem() is old:
                self.scene.wires.remove(wire);self.scene.removeItem(wire)
        self.scene.removeItem(old)
        pde=self.make_node('PDE residual' if (config.physics=='incompressible_2d' or not config.pde_preset) else 'Predefined PDE','',480,40)
        if config.adaptive_sampling:
            old_interior=interior
            title='Residual refinement (RAR)' if config.adaptive_sampling['method']=='rar' else 'Importance sampling'
            interior=self.make_node(title,'',old_interior.pos().x(),old_interior.pos().y())
            for wire in list(self.scene.wires):
                if wire.target.parentItem() is old_interior:
                    self.scene.wires.remove(wire);self.scene.removeItem(wire)
                    self.scene.connect_nodes(wire.source.parentItem(),interior,wire.target.name)
            self.scene.removeItem(old_interior)
        if config.method in ('self_adaptive','lra','expert','scale','gpinn','rba','dsgnar','fbpinn'):
            recipe=fbpinn if config.method=='fbpinn' else dsgnar if config.method=='dsgnar' else residual_attention if config.method=='rba' else gradient_enhanced if config.method=='gpinn' else scale if config.method=='scale' else expert if config.method=='expert' else self_adaptive if config.method=='self_adaptive' else learning_rate_annealing
            title=next(title for kind,title,_,_ in recipe.COMPONENTS if kind==recipe.ROOT)
            old_method=method;method=self.make_node(title,'',old_method.pos().x(),old_method.pos().y())
            for wire in list(self.scene.wires):
                if wire.target.parentItem() is old_method:
                    self.scene.wires.remove(wire);self.scene.removeItem(wire)
                    self.scene.connect_nodes(wire.source.parentItem(),method,wire.target.name)
            self.scene.removeItem(old_method)
        for node in self.scene.nodes():
            if node.kind in PARAMETERS:node.settings['parameters']=parameters_for(node.kind,config)
        boundary=next(n for n in self.scene.nodes() if role(n.kind)=='boundary')
        self.scene.connect_nodes(interior,pde);self.scene.connect_nodes(boundary,pde,'boundary_points');self.scene.connect_nodes(pde,method)
        comparison=None
        output_titles=('Training Monitor','Solution Plot','Comparison','CSV Export') if example.reference else ('Training Monitor','Solution Plot','CSV Export','ParaView Export')
        if identifier in ('dsgnar_wave','fbpinn_wave_progressive') or (config.is_3d and 'ParaView Export' not in output_titles):output_titles+=('ParaView Export',)
        for index,title in enumerate(output_titles):
            node=self.add_node(title);node.setPos(1000,index*150);self.scene.connect_nodes(method,node)
            if node.kind=='comparison':comparison=node
        if example.reference:
            reference=self.add_node('Reference');reference.setPos(730,500)
            reference.settings['reference_expression']=example.reference;self.scene.connect_nodes(reference,comparison)
        self._resetting=False;self.scene.clearSelection();pde.setSelected(True)
        self.settings_changed();self.validate_model();self.fit_model()
        self.undo_stack.clear();self.undo_stack.setClean();self.update_document_title()
        self.statusBar().showMessage(example.label+' · '+example.description+' · views remain closed')
        return True

    def request_training_data_example(self):
        if not self.is_running() and self.confirm_discard():self.load_training_data_example()

    def load_training_data_example(self):
        if self.is_running() or self.scene.locked:return False
        from ..templates.prepared_triangle import prepared_triangle_config
        root=Path(__file__).resolve().parents[2]
        directory=Path('assets/training/triangle') if Path.cwd()==root else root/'assets/training/triangle'
        self.reset_template();self._resetting=True;self.config=prepared_triangle_config(directory)
        for old_kind,title in [('interior','Interior data'),('boundary','Boundary data')]:
            old=next(n for n in self.scene.nodes() if n.kind==old_kind)
            new=self.make_node(title,'',old.pos().x(),old.pos().y())
            for wire in list(self.scene.wires):
                if wire.source.parentItem() is old or wire.target.parentItem() is old:
                    self.scene.wires.remove(wire);self.scene.removeItem(wire)
                    if wire.source.parentItem() is old:self.scene.connect_nodes(new,wire.target.parentItem(),wire.target.name)
                    else:self.scene.connect_nodes(wire.source.parentItem(),new,wire.target.name)
            self.scene.removeItem(old)
        for node in self.scene.nodes():
            if node.kind in PARAMETERS:node.settings['parameters']=parameters_for(node.kind,self.config)
        method=next(n for n in self.scene.nodes() if n.kind=='method')
        monitor=self.add_node('Training Monitor');monitor.setPos(1000,-80);self.scene.connect_nodes(method,monitor)
        comparison=self.add_node('Comparison');comparison.setPos(1000,130);self.scene.connect_nodes(method,comparison)
        reference=self.add_node('Reference');reference.setPos(730,530);reference.settings['reference_expression']='x*x+y*y';self.scene.connect_nodes(reference,comparison)
        points=self.add_node('Evaluation points');points.setPos(730,370)
        points.settings['source_data']=dict(path=str(directory/'evaluation.csv'),coordinates='x,y',values='',ids='point_id');self.scene.connect_nodes(points,comparison)
        for i,title in enumerate(('CSV Export','ParaView Export')):
            output=self.add_node(title);output.setPos(1240,130+i*150);self.scene.connect_nodes(comparison,output)
        self._resetting=False;self.scene.clearSelection()
        next(n for n in self.scene.nodes() if n.kind=='boundary_data').setSelected(True)
        self.settings_changed();self.validate_model();self.fit_model()
        self.undo_stack.clear();self.undo_stack.setClean();self.update_document_title()
        self.statusBar().showMessage('Prepared triangle · named imported sets · mixed scalar conditions · supplied evaluation points · views stay closed')
        return True

    def request_evaluation_example(self):
        if not self.is_running() and self.confirm_discard():self.load_evaluation_example()

    def load_evaluation_example(self):
        if self.is_running():return False
        self.load_example('interval_poisson')
        reference=next(n for n in self.scene.nodes() if n.kind=='reference')
        comparison=next(n for n in self.scene.nodes() if n.kind=='comparison')
        export=next(n for n in self.scene.nodes() if n.kind=='export')
        for wire in list(self.scene.wires):
            if wire.source.parentItem() is reference or wire.target.parentItem() is export:
                self.scene.wires.remove(wire);self.scene.removeItem(wire)
        self.scene.removeItem(reference)
        points=self.add_node('Evaluation points');points.setPos(750,500)
        values=self.add_node('Reference data');values.setPos(750,650)
        points.settings['source_data']=dict(path='assets/evaluation/supplied-points.csv',coordinates='x',values='',ids='point_id')
        values.settings['source_data']=dict(path='assets/evaluation/reference-values.csv',coordinates='x',values='u',ids='point_id')
        # Resolve demo resources outside the repository CWD without persisting a new format.
        root=Path(__file__).resolve().parents[2]
        if Path.cwd()!=root:
            for node in (points,values):node.settings['source_data']['path']=str(root/node.settings['source_data']['path'])
        self.scene.connect_nodes(values,comparison,'reference');self.scene.connect_nodes(points,comparison,'points')
        solution=next(n for n in self.scene.nodes() if n.kind=='solution');self.scene.connect_nodes(points,solution,'points')
        self.scene.connect_nodes(comparison,export,'comparison')
        paraview=self.add_node('ParaView Export');paraview.setPos(1250,360);self.scene.connect_nodes(comparison,paraview,'comparison')
        self.graph_changed();self.validate_model();self.fit_model();self.undo_stack.clear();self.undo_stack.setClean();self.update_document_title()
        self.statusBar().showMessage('Supplied points example · shuffled reference IDs · explicit CSV/VTU comparison exports · views remain closed')
        return True

    def show_quick_insert(self,position,screen_position,source_port=None):
        if self.is_running() or self.scene.locked:return
        if self.quick_insert is not None:self.quick_insert.reject()
        popup=QuickInsert(self,source_port=source_port)
        self.quick_insert=popup
        if source_port is not None:
            popup.blockChosen.connect(lambda title,s=source_port,p=position:self.add_and_connect_node(title,p,s))
        else:
            popup.blockChosen.connect(lambda title:self.add_node(title,position))
        def finished():
            if self.quick_insert is popup:self.quick_insert=None
            self.view.setFocus()
        popup.finished.connect(finished)
        popup.move(screen_position)
        popup.show()
        screen=popup.screen().availableGeometry()
        popup.move(max(screen.left(),min(screen_position.x(),screen.right()-popup.width()+1)),
                   max(screen.top(),min(screen_position.y(),screen.bottom()-popup.height()+1)))
        popup.library.search.setFocus()

    def add_and_connect_node(self,title,position,source_port):
        if self.is_running() or self.scene.locked or title not in KINDS or source_port is None or not isValid(source_port) or source_port.scene() is not self.scene or not source_port.output:return None
        point=self.scene.snap_point(position-QPointF(0,40))
        node=Node(title,'Not configured',point.x(),point.y())
        target_port=next((port for port in node.inputs.values() if compatible(source_port.data_type,port.data_type)),None)
        if target_port is None:return None
        if node.kind=='jorvik_geometry':
            try:self.jorvik_document(node,create=True)
            except (OSError,ValueError,ImportError) as error:
                QMessageBox.warning(self,'Jorvik document could not be created',str(error));return None
        if node.kind in OUTPUT_KINDS:
            dim=len(self.config.spatial_time_bounds[0])
            node.settings['resolution']=5 if dim>=4 else 9 if dim==3 else 101 if self.config.shape=='Interval' else 41
            node.title=title+' '+str(1+sum(n.kind==node.kind for n in self.scene.nodes()))
        wire=Wire(source_port,target_port)
        def add():
            self.scene.addItem(node)
            self.scene.addItem(wire);self.scene.wires.append(wire);wire.update_path()
            self.scene.clearSelection();node.setSelected(True)
            self.graph_changed()
        def remove():
            if wire in self.scene.wires:self.scene.wires.remove(wire)
            self.scene.removeItem(wire)
            self.scene.removeItem(node)
            self.graph_changed()
        self.push_edit('Add and connect '+title,add,remove)
        return node

    def replace_recipe_parts(self,text,old_nodes,old_wires,new_nodes,new_wires,selected):
        """One reversible structural edit; retain objects and external block IDs."""
        original_wires=list(self.scene.wires)
        changed_wires=[w for w in original_wires if w not in old_wires]+new_wires
        def swap(remove_nodes,remove_wires,add_nodes,add_wires,selection,order):
            self.scene.cancel_wire();self.scene.blockSignals(True)
            try:
                self.scene.clearSelection()
                for wire in remove_wires:
                    self.scene.wires.remove(wire);self.scene.removeItem(wire)
                for node in remove_nodes:self.scene.removeItem(node)
                for node in add_nodes:self.scene.addItem(node)
                for wire in add_wires:
                    self.scene.addItem(wire);self.scene.wires.append(wire);wire.update_path()
                self.scene.wires[:]=order
                for node in selection:node.setSelected(True)
            finally:self.scene.blockSignals(False)
            self.graph_changed();self.selection_changed()
        self.push_edit(text,
            lambda:swap(old_nodes,old_wires,new_nodes,new_wires,selected,changed_wires),
            lambda:swap(new_nodes,new_wires,old_nodes,old_wires,old_nodes,original_wires))

    def recipe_components(self,parameters,position,recipe=baseline):
        parts=recipe.split(parameters);nodes={}
        for kind,title,offset,_ in recipe.COMPONENTS:
            node=Node(title,'',position.x()+offset[0],position.y()+offset[1])
            node.settings['parameters']=parts[kind];nodes[kind]=node
        wires=[Wire(nodes[source].output,nodes[target].inputs[port])
               for source,target,port in recipe.CONNECTIONS]
        return nodes,wires

    def insert_expanded_recipe(self,recipe=baseline):
        if self.is_running() or self.scene.locked:return False
        position=self.view.mapToScene(self.view.viewport().rect().center())-QPointF(85,40)
        nodes,wires=self.recipe_components(deepcopy(recipe.DEFAULTS),position,recipe)
        self.replace_recipe_parts('Insert expanded '+recipe.NAME,[],[],list(nodes.values()),wires,list(nodes.values()))
        self.statusBar().showMessage(recipe.NAME+' inserted · connect PDE and BC inputs · replace the network through its typed input')
        return nodes[recipe.ROOT]

    def expand_recipe(self,node):
        if self.is_running() or self.scene.locked or node.scene() is not self.scene or node.kind not in COMPACT_RECIPES:return False
        self.commit_inspector()
        recipe=COMPACT_RECIPES[node.kind]
        nodes,wires=self.recipe_components(node.settings['parameters'],node.pos(),recipe)
        root=nodes[recipe.ROOT];root.identifier=node.identifier
        if node.settings.get('label'):root.settings['label']=node.settings['label']
        if node.settings.get('network_label'):nodes['network'].settings['label']=node.settings['network_label']
        external=[w for w in self.scene.wires if w.source.parentItem() is node or w.target.parentItem() is node]
        for wire in external:
            source=root.output if wire.source.parentItem() is node else wire.source
            target=root.inputs[wire.target.name] if wire.target.parentItem() is node else wire.target
            wires.append(Wire(source,target))
        self.replace_recipe_parts('Expand '+recipe.NAME,[node],external,list(nodes.values()),wires,[root])
        self.statusBar().showMessage(recipe.NAME+' expanded · edit or replace the network · right-click the trainer to collapse')
        return root

    def collapse_recipe(self,node):
        if self.is_running() or self.scene.locked or node.scene() is not self.scene or node.kind not in TRAINER_RECIPES:return False
        self.commit_inspector()
        incoming=[w for w in self.scene.wires if w.target is node.inputs['network']]
        if len(incoming)!=1 or incoming[0].source.parentItem().kind!='network':
            self.statusBar().showMessage('Collapse needs one connected supported neural network.');return False
        internal=incoming[0];network=internal.source.parentItem()
        if any(w.source.parentItem() is network and w is not internal for w in self.scene.wires):
            self.statusBar().showMessage('This network is shared. Keep it expanded or connect a private network before collapsing.');return False
        recipe=TRAINER_RECIPES[node.kind]
        try:parameters=recipe.combine(network.settings['parameters'],node.settings['parameters'])
        except ValueError as error:self.statusBar().showMessage(str(error));return False
        compact=Node(recipe.NAME,'',node.pos().x(),node.pos().y())
        compact.identifier=node.identifier;compact.settings['parameters']=parameters
        if node.settings.get('label'):compact.settings['label']=node.settings['label']
        if network.settings.get('label'):compact.settings['network_label']=network.settings['label']
        old=[w for w in self.scene.wires if w.source.parentItem() in (node,network) or w.target.parentItem() in (node,network)]
        wires=[]
        for wire in old:
            if wire is internal:continue
            source=compact.output if wire.source.parentItem() is node else wire.source
            target=compact.inputs[wire.target.name] if wire.target.parentItem() is node else wire.target
            wires.append(Wire(source,target))
        self.replace_recipe_parts('Collapse '+recipe.NAME,[network,node],old,[compact],wires,[compact])
        self.statusBar().showMessage(recipe.NAME+' collapsed · component settings retained · double-click to expand')
        return compact

    def add_node(self,title,position=None):
        if self.is_running() or self.scene.locked or title not in KINDS:return
        center=position if position is not None else self.view.mapToScene(self.view.viewport().rect().center())
        point=self.scene.snap_point(center-QPointF(140,75) if KINDS[title]=='annotation' else center-QPointF(85,40))
        node=Node(title,'Not configured',point.x(),point.y())
        if node.kind=='jorvik_geometry':
            try:self.jorvik_document(node,create=True)
            except (OSError,ValueError,ImportError) as error:
                QMessageBox.warning(self,'Jorvik document could not be created',str(error));return
        if node.kind in OUTPUT_KINDS:
            dim=len(self.config.spatial_time_bounds[0])
            node.settings['resolution']=5 if dim>=4 else 9 if dim==3 else 101 if self.config.shape=='Interval' else 41
            node.title=title+' '+str(1+sum(n.kind==node.kind for n in self.scene.nodes()))
        def add():
            self.scene.addItem(node)
            self.scene.clearSelection();node.setSelected(True);self.presentation_changed() if node.kind=='annotation' else self.graph_changed()
        def remove():
            self.scene.removeItem(node);self.presentation_changed() if node.kind=='annotation' else self.graph_changed()
        self.push_edit('Add '+title,add,remove)
        return node

    def delete_selected(self):
        if not self.is_running() and not self.scene.locked and not self.project_workspace.busy:self.scene.delete_selection()

    def is_running(self):
        return self.worker is not None or (bool(getattr(getattr(self,'study_execution_dialog',None),'active',False)) or bool(getattr(getattr(self,'resource_probe_dialog',None),'active',False)))

    def preserve_evaluation_weights(self):
        model=self.last_run.model if self.last_run is not None and self.last_run.model is not None else None
        checkpoint=self.loaded_checkpoint
        config=getattr(self,'_trained_config',None)
        if config is None:
            model=getattr(self,'_evaluation_model',None);checkpoint=getattr(self,'_evaluation_checkpoint',None);config=getattr(self,'_evaluation_config',None)
        try:
            current=assemble(self.scene.nodes(),self.scene.wires)
            same=config is not None and not self._resetting and same_physics(current,config)
        except (ValueError,KeyError,AttributeError):same=False
        self._evaluation_model=model if same else None
        self._evaluation_checkpoint=deepcopy(checkpoint) if same and model is None else None
        self._evaluation_config=deepcopy(config) if same else None

    def evaluate_trained_outputs(self):
        if self.is_running() or self.scene.locked or self.project_workspace.busy or not self.validate_model():return False
        model=self.last_run.model if self.last_run is not None and self.last_run.model is not None else None
        checkpoint=self.loaded_checkpoint
        config=getattr(self,'_trained_config',None)
        if model is None and checkpoint is None:
            model=getattr(self,'_evaluation_model',None);checkpoint=getattr(self,'_evaluation_checkpoint',None);config=getattr(self,'_evaluation_config',None)
        if config is None or not same_physics(config,self.config) or model is None and checkpoint is None:
            self.statusBar().showMessage('Train or reopen a matching run before evaluating outputs.');return False
        requests=self.scene.output_requests(self.config)
        if model is not None:checkpoint=model.training_state()
        self.loaded_checkpoint=checkpoint;self._trained_config=deepcopy(config)
        self.monitor_records={node.identifier:list(enumerate(checkpoint['loss_history'],1))[-node.settings['history_limit']:] for node in self.scene.nodes() if node.kind=='monitor' and output_enabled(node)}
        self.result=None;self.set_busy(True);self.progress_bar.setRange(0,0)
        if model is not None and str(model.device)!=self.execution_device():model=None
        self.active_output_ids={r.identifier for r in requests}
        self.refresh_result_status('Evaluating')
        self.worker=EvaluationWorker(deepcopy(self.config),requests,model=model,checkpoint=checkpoint,parent=self,wall_time_seconds=self.job_time_limit_seconds)
        self.worker.completed.connect(self.training_completed);self.worker.failed.connect(self.training_failed);self.worker.finished.connect(self.training_finished)
        self.log.appendPlainText('Evaluating requested outputs · trained weights retained · no optimizer updates')
        self.worker.start();self.update_run_actions();return True

    def refresh_result_status(self,phase=None):
        from .result_freshness import refresh
        refresh(self,phase)
        for identifier,dialog in list(getattr(self,'error_norm_dialogs',{}).items()):
            if not isValid(dialog):self.error_norm_dialogs.pop(identifier,None)
            elif dialog.owner() is None:
                dialog.close();dialog.deleteLater();self.error_norm_dialogs.pop(identifier,None)
            else:dialog.check_current(force=phase in ('changed','Running','Evaluating','Failed'))
        for identifier,dialog in list(getattr(self,'sample_point_dialogs',{}).items()):
            if not isValid(dialog):self.sample_point_dialogs.pop(identifier,None)
            elif dialog.owner() is None:
                dialog.close();dialog.deleteLater();self.sample_point_dialogs.pop(identifier,None)
            elif phase in ('changed','Running','Evaluating','Failed') or self.is_running():
                dialog.clear('Run data changed or a job is active. Refresh after completion to inspect retained points.')
            else:dialog.setWindowTitle(dialog.owner().title+' · Retained PDE points')

    def clear_run_data(self):
        self.refresh_result_status('changed')
        self._trained_config=None
        self.loaded_checkpoint=None
        self.result=None
        self.monitor_records={}
        self.active_monitors=set()
        self.output_views.clear_data()
        if self.last_run is not None:
            self.last_run.model=None
            self.last_run.deleteLater()
            self.last_run=None
        self.update_run_actions()

    def graph_changed(self):
        self.scene.reroute_wires()
        if getattr(self,'validation_report_dialog',None) is not None:self.validation_report_dialog.mark_stale()
        if getattr(self,'project_data_dialog',None) is not None:self.project_data_dialog.mark_stale()
        self.preserve_evaluation_weights()
        self.clear_run_data()
        self.output_views.sync(self.scene.nodes())
        self.sync_rectangle_previews()
        self.refresh_descriptions()
        self.progress_bar.setValue(0)
        self.validation.setText('Graph changed. Validate the model before training.')

    def refresh_descriptions(self):
        for node in self.scene.nodes():
            if node.kind=='annotation':self.refresh_note(node);continue
            c=self.config_for_node(node)
            st_dim=len(c.spatial_time_bounds[0])
            actual=int(c.points**.5)**2 if len(c.bounds[0])==2 and c.sampling=='grid' else c.points
            domain_detail=(
                f'x,y,z,t · {c.x_max-c.x_min:g} × {c.y_max-c.y_min:g} × {c.z_max-c.z_min:g} × {c.t_max-c.t_min:g}' if c.shape=='SpaceTime3D'
                else f'x,y,z · {c.x_max-c.x_min:g} × {c.y_max-c.y_min:g} × {c.z_max-c.z_min:g}' if c.is_3d
                else f'x,y,t · {c.x_max-c.x_min:g} × {c.y_max-c.y_min:g} × {c.t_max-c.t_min:g}' if st_dim==3
                else f'x,t · {c.x_max-c.x_min:g} × {c.y_max-c.y_min:g}' if c.is_time_dependent
                else f'x: {c.x_min:g}…{c.x_max:g}' if c.shape=='Interval'
                else f'{c.x_max-c.x_min:g} × {c.y_max-c.y_min:g}'
            )
            if c.parametric_axes:
                domain_detail+=' · '+', '.join(f'{ax["name"]}∈[{ax["min"]:g},{ax["max"]:g}]' for ax in c.parametric_axes)
            details={'observations':'Measured u · fixed (x,t) rows','inverse_pde':'u_t + λ1 u u_x − λ2 u_xx = 0','inverse_method':f'Joint Adam · {c.iterations} updates','inverse_recipe':f'Inverse Burgers · {c.iterations} updates','domain':domain_detail,
                     'rar':f'RAR · every {c.adaptive_sampling.get("interval",100)} updates',
                     'importance':f'{actual} points · '+('field gradient' if c.adaptive_sampling.get('score')=='field_gradient' else 'residual importance'),
                     'interior_data':'Supplied PDE coordinates','boundary_data':f'{len(c.boundary_data)} imported sets',
                     'interior':'Imported PDE points' if c.interior_data else f'{actual} points · {c.sampling}',
                     'boundary':f'{len(c.constraint_names)} conditions · shared initial points' if c.pde_preset=='wave_1d' else f'{len(c.constraint_names)} named sets · random' if c.is_paper_case or c.pde_preset in ('kdv_1d','wave_1d') else f'{len(c.sides)} sets · {sum(c.boundary_recipe(s).points for s in c.sides) if len(c.bounds[0])>=2 and c.shape!="Prepared2D" else len(c.sides) if c.shape=="Interval" else 0} points', 'pde':'Steady flow · u, v, p' if c.physics=='incompressible_2d' else c.pde_expression or f'Δu + {c.source:g} = 0',
                     'bc':'Case initial/boundary constraints' if c.is_paper_case or c.pde_preset in ('kdv_1d','wave_1d') else 'Component BCs + p gauge' if c.physics=='incompressible_2d' else ', '.join(c.bc_types.get(s,'Dirichlet')[0] for s in c.sides),
                     'recipe':f'Baseline · Adam · {c.iterations} steps',
                     'dsgnar_recipe':f'DSGNAR · {c.iterations} attempts','dsgnar_method':f'SVD · sketch {c.dsgnar_settings["sketch_size"]}',
                     'fbpinn_recipe':self._fbpinn_detail(c,compact=True),'fbpinn_method':self._fbpinn_detail(c,compact=False),
                     'rba_recipe':f'RBA · {c.iterations} steps','rba_method':'Fixed-point residual attention',
                     'gpinn_recipe':f'gPINN · {c.iterations} steps','gpinn_method':'Flow component residual gradients' if c.physics=='incompressible_2d' else 'Scalar residual gradients',
                     'scale_recipe':f'Scale · {c.iterations} steps','scale_method':'Sequential residual correction',
                     'expert_recipe':f'Expert · {c.iterations} steps', 'expert_method':f'Causal · {c.expert_settings["chunks"]} chunks' if c.is_time_dependent else 'Steady · gradient balance',
                     'lra_recipe':f'LRA · {c.iterations} steps', 'lra_method':f'Gradient balance · every {c.lra_interval}',
                     'sa_recipe':f'SA-PINN · {c.iterations} steps', 'sa_method':f'Adam min/max · {c.iterations} steps',
                     'network':NETWORK_NAMES[c.network_type]+' · '+' → '.join(map(str,c.layers)), 'method':f'{"Hard BC · " if c.method=="hard_dirichlet" else ""}Adam · {c.iterations} steps · lr {c.lr:g}',
                     'predefined_pde':PREDEFINED_PDES.get(c.pde_preset,PREDEFINED_PDES['poisson']).label,
                     'solution':'Requested field table' if c.is_time_dependent or len(c.field_names)>1 or c.is_3d or c.parametric_axes else 'Requested prediction plot', 'monitor':'Requested loss history', 'export':'Explicit CSV data request', 'paraview':'Explicit ParaView data request',
                     'evaluation_points':'Supplied coordinates / IDs','reference_data':'Supplied reference fields',
                     'comparison':'Model + explicit reference source', 'reference':'Explicit user reference required' if c.is_time_dependent or c.is_paper_case else 'Explicit Couette reference' if c.physics=='incompressible_2d' else 'Explicit Poisson reference'}
            if c.pde_preset=='expert_cavity':details['predefined_pde']=f'Lid-driven cavity · Re={abs(c.bc_values["top"])*(c.y_max-c.y_min)/c.viscosity:g}' if c.viscosity>0 else 'Lid-driven cavity · invalid viscosity'
            if node.kind=='domain':node.title={'SpaceTime1D':'1D space–time','SpaceTime2D':'2D space–time','Channel2D':'Channel / cylinder','ChannelTime2D':'Space–time channel / cylinder','Prepared2D':'Coordinate bounds','Box3D':'3D box','SpaceTime3D':'3D space–time','SphereObstacle3D':'3D box / sphere'}.get(c.shape,c.shape)
            if node.kind=='boundary':node.title='Case sample sets' if c.is_paper_case or c.pde_preset in ('kdv_1d','wave_1d') else 'Boundary / initial points' if c.is_time_dependent else 'Boundary points'
            if node.kind=='bc':node.title='Case conditions' if c.is_paper_case or c.pde_preset in ('kdv_1d','wave_1d') else 'Boundary / initial conditions' if c.is_time_dependent else 'Boundary condition'
            if node.kind=='network':node.title='Neural network' if c.network_type=='fcnn' else NETWORK_NAMES[c.network_type]
            details['jorvik_geometry']='Selected document · update samples' if node.settings.get('jorvik_files',{}).get('needs_update') else 'Planar samples applied' if node.settings.get('jorvik',{}).get('sha256') else 'Edit geometry · update samples'
            node.type_title=node.title if node.kind in ('domain','boundary','bc','network') else TYPE_NAMES[node.kind]
            if node.settings.get('label'):node.title=node.settings['label']
            node.detail=details[node.kind]
            if node.kind=='reference' and (node.settings.get('reference_expression') or node.settings.get('reference_data')):node.detail='Explicit user reference'
            extra=''
            if role(node.kind)=='method':extra=f'\nMethod: {c.method} · Adam lr {c.lr:g} · {c.iterations} updates'
            elif node.kind=='network':extra='\nCoordinates: '+', '.join(c.coordinate_names)+' → fields: '+', '.join(c.field_names)
            node.setToolTip(block_tooltip(node,node.title+'\n'+node.detail+extra+'\n\n'+describe_block(node.kind)))
            from .graph_explanations import port_text
            for port in list(node.inputs.values())+([node.output] if node.output else []):port.setToolTip(literal_tooltip(port_text(port)))
            node.update()
            if node.isSelected():
                self.name.setText(node.title);self.detail.setText(node.detail)
        for wire in self.scene.wires:wire.update_path()
        self.refresh_result_status();self.refresh_dependencies()

    def parameter_owner(self,attribute):
        kind=OWNERS[attribute]
        selected=[n for n in self.scene.nodes() if n.isSelected() and (role(n.kind)==kind or n.kind in COMPACT_RECIPES) and attribute in PARAMETERS.get(n.kind,())]
        candidates=selected or [n for n in self.scene.nodes() if (role(n.kind)==kind or n.kind in COMPACT_RECIPES) and attribute in PARAMETERS.get(n.kind,())]
        return candidates[0] if candidates else None

    def config_for_node(self,node,*,create=False):
        try:base=assemble(self.scene.nodes(),self.scene.wires,require_all=False)
        except (ValueError,OSError):base=self.config
        result=overlay(base,node.kind,node.settings['parameters']) if node.kind in PARAMETERS else deepcopy(base)
        result.device=self.execution_device()
        try:return self.project_workspace.resolve_config(result,create=create)
        except FileNotFoundError:
            if create:raise
            return result # Metadata inspection must still work without owned files.

    def change(self,attribute,value,edit_token=None):
        if attribute=='device':return self.set_application_device(value)
        node=self.parameter_owner(attribute)
        old=deepcopy(getattr(self.config_for_node(node),attribute)) if node else deepcopy(getattr(self.config,attribute))
        if attribute in ('interior_data','boundary_data'):
            old=self.project_workspace.portable_document(old);value=self.project_workspace.portable_document(value)
        if old==value:return
        value=deepcopy(value)
        def apply(current):
            if node is not None:node.settings['parameters'][attribute]=encode_parameter(attribute,current)
            setattr(self.config,attribute,deepcopy(current))
            if attribute in ('interior_data','boundary_data'):self.config=self.project_workspace.resolve_config(self.config)
            self.settings_changed()
            if edit_token is None or attribute in ('shape','physics') or (attribute=='viscosity' and self.config.pde_preset=='expert_cavity'):self.selection_changed()
        merge=(node.identifier if node else None,attribute,edit_token) if edit_token is not None else None
        self.push_edit('Change '+attribute.replace('_',' '),lambda:apply(value),lambda:apply(old),merge)

    def settings_changed(self):
        if getattr(self,'validation_report_dialog',None) is not None:self.validation_report_dialog.mark_stale()
        if getattr(self,'project_data_dialog',None) is not None:self.project_data_dialog.mark_stale()
        self.preserve_evaluation_weights()
        self.clear_run_data()
        self.progress_bar.setRange(0,self.config.iterations);self.progress_bar.setValue(0)
        self.refresh_descriptions()
        self.sync_rectangle_previews()
        owners={node.identifier:node for node in self.scene.nodes()}
        for (identifier,_),(_,preview) in self.rectangle_previews.items():
            preview.config=self.config_for_node(owners[identifier]);preview.update()
        try:self.config.validate();self.validation.setText('Settings ready. Connections are checked before training.' if any(n.kind in PARAMETERS for n in self.scene.nodes()) else 'No executable PINN graph yet. Add components, then Validate.')
        except ValueError as error:self.validation.setText(str(error))
        self.statusBar().showMessage('Settings changed · previous results cleared')

    def show_dataset_cleanup(self):
        from .dataset_cleanup_dialog import DatasetCleanupDialog
        dialog=getattr(self,'dataset_cleanup_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=DatasetCleanupDialog(self);self.dataset_cleanup_dialog=dialog
        dialog.refresh();dialog.show();dialog.raise_()
        return dialog

    def show_project_data(self):
        from .project_data import ProjectDataDialog
        dialog=getattr(self,'project_data_dialog',None)
        if dialog is None:
            dialog=ProjectDataDialog(self);self.project_data_dialog=dialog
        else:dialog.refresh()
        dialog.show();dialog.raise_();dialog.activateWindow()
        return dialog

    def dataset_label(self,source):
        if not source:return 'No source mapped.'
        path=self.project_workspace.portable(source['path'])
        if path.startswith('margam-owned:'):return 'Project copy · '+Path(path).name
        return 'Linked file · '+path

    def record_dataset_import(self,node,slot,source,apply):
        if self.is_running() or self.scene.locked:return
        from .source_fingerprints import accepted_fingerprint,current_source
        fingerprint=accepted_fingerprint(self.project_workspace,source)
        old=deepcopy(node.settings.get('data_fingerprints',{}))
        updated={key:value for key,value in old.items() if self.project_workspace.portable_document(current_source(node.settings,key))==value['source']}
        updated[slot]=fingerprint
        if old==updated and self.project_workspace.portable_document(current_source(node.settings,slot))==fingerprint['source']:return
        self.undo_stack.beginMacro('Map dataset and record fingerprint')
        try:
            apply()
            self.change_output(node,'data_fingerprints',updated)
        finally:self.undo_stack.endMacro()
        if slot=='interior_data' or slot.startswith('boundary:'):
            # Re-accepting changed training bytes must not retain old prediction
            # weights merely because an external pathname stayed the same.
            self._evaluation_model=None;self._evaluation_checkpoint=None;self._evaluation_config=None
            self.clear_run_data()

    def edit_evaluation_data(self,node):
        if self.is_running() or self.scene.locked:return
        from .evaluation_mapping import EvaluationMappingDialog
        try:config=self.scene.compile_config()
        except ValueError:config=deepcopy(self.config)
        dialog=EvaluationMappingDialog(config,node.settings.get('source_data',{}),self,reference=node.kind=='reference_data')
        if dialog.exec()!=dialog.DialogCode.Accepted:return
        try:source=dialog.store_source()
        except Exception as error:QMessageBox.warning(self,'Data could not be imported',str(error));return
        try:self.record_dataset_import(node,'source_data',source,lambda:self.change_output(node,'source_data',source))
        except Exception as error:QMessageBox.warning(self,'Data could not be imported',str(error));return
        self.selection_changed()

    def add_boundary_data_set(self):
        if self.is_running() or self.scene.locked or self.project_workspace.busy:return
        if len(self.config.boundary_data)>=64:self.validation.setText('At most 64 boundary sets are supported.');return
        if self.config.shape=='Prepared2D':name,ok=QInputDialog.getText(self,'Add boundary point set','Set name (letters, digits, underscore or hyphen):')
        else:name,ok=QInputDialog.getItem(self,'Add boundary point set','Named side:',list(self.config.sides),0,False)
        if not ok:return
        from ..components.training_data import valid_boundary_name
        if not valid_boundary_name(name) or name in self.config.boundary_data:
            self.validation.setText('Use a unique set name starting with a letter; pde and total are reserved.');return
        self.edit_point_data(name)

    def edit_point_data(self,side=None,reference=None):
        if reference is None and side is None and any(n.isSelected() and n.kind=='observations' for n in self.scene.nodes()):return self.edit_observations()
        if self.is_running() or self.scene.locked:return
        source=reference.settings.get('reference_data',{}) if reference is not None else self.config.boundary_data.get(side,{}) if side else self.config.interior_data
        if source and Path(source['path']).suffix.lower()=='.nc':
            from ..components.prepared_data import read_points
            try:
                points,normals,_=read_points(source,2)
                QMessageBox.information(self,'Jorvik sample dataset',str(len(points))+' points · '+('outward normals supplied' if normals is not None else 'no normals')+'\n'+str(points[:5])+'\nChange dataset assignments with Update from Jorvik on its geometry block.')
            except (OSError,ValueError,ImportError) as error:QMessageBox.warning(self,'Dataset could not be read',str(error))
            return
        dialog=DataMappingDialog(len(self.config.bounds[0]),source,self,coordinate_only=reference is None and side is None,components=len(self.config.field_names) if reference is not None else 1,allow_values=reference is not None or self.config.physics=='scalar',require_values=reference is not None)
        if dialog.exec()!=DataMappingDialog.DialogCode.Accepted:return
        try:mapped=dialog.store_source()
        except Exception as error:QMessageBox.warning(self,'Data could not be imported',str(error));return
        if reference is not None:
            node=reference;slot='reference_data';apply=lambda:self.change_output(reference,'reference_data',mapped)
        elif side:
            node=self.parameter_owner('boundary_data');slot='boundary:'+side
            values=deepcopy(self.config.boundary_data);values[side]=mapped;apply=lambda:self.change('boundary_data',values)
        else:
            node=self.parameter_owner('interior_data');slot='interior_data';apply=lambda:self.change('interior_data',mapped)
        try:self.record_dataset_import(node,slot,mapped,apply)
        except Exception as error:QMessageBox.warning(self,'Data could not be imported',str(error));return
        self.selection_changed()

    def forget_dataset_source(self,node,slot,apply):
        if self.is_running() or self.scene.locked:return
        records=deepcopy(node.settings.get('data_fingerprints',{})) if node is not None else {}
        if slot not in records:apply();return
        records.pop(slot)
        self.undo_stack.beginMacro('Clear dataset and fingerprint')
        try:
            apply();self.change_output(node,'data_fingerprints',records)
        finally:self.undo_stack.endMacro()

    def clear_point_data(self,side=None,reference=None):
        if reference is not None:
            node=reference;slot='reference_data';apply=lambda:self.change_output(reference,'reference_data',{})
        elif side:
            node=self.parameter_owner('boundary_data');slot='boundary:'+side
            values=deepcopy(self.config.boundary_data);values.pop(side,None)
            def apply(side=side,values=values):
                prune=side not in ('left','right','bottom','top')
                if prune:self.undo_stack.beginMacro('Clear boundary dataset')
                try:
                    self.change('boundary_data',values)
                    if prune:
                        for key in ('bc_weights','bc_types','bc_values','bc_targets','bc_operators'):
                            if side in getattr(self.config,key,{}):
                                pruned=deepcopy(getattr(self.config,key))
                                pruned.pop(side,None)
                                self.change(key,pruned)
                finally:
                    if prune:self.undo_stack.endMacro()
        else:
            node=self.parameter_owner('interior_data');slot='interior_data';apply=lambda:self.change('interior_data',{})
        self.forget_dataset_source(node,slot,apply)
        self.selection_changed()

    def scale_settings_fields(self):
        self.property_section('Scale-PINN correction')
        for key,label in [('tau_sc','Sequential scale τsc'),('tau_alpha','Smoothing scale τα'),('gamma','Spatial smoothing γ'),('strength','Correction strength')]:
            spin=QDoubleSpinBox();spin.setObjectName('scale_'+key);spin.setDecimals(8);spin.setRange(0. if key in ('gamma','strength') else .00000001,1000000.);spin.setValue(self.config.scale_settings[key]);spin.setKeyboardTracking(False)
            spin.valueChanged.connect(lambda value,k=key:self.change_scale_option(k,value));self.form.addRow(label,spin)
        fresh=QCheckBox('Refresh random samples every update');fresh.setObjectName('scale_fresh');fresh.setChecked(self.config.scale_settings['fresh']);fresh.toggled.connect(lambda value:self.change_scale_option('fresh',value));self.form.addRow(fresh)
        note=QLabel('PDE residual + M(current) − stop-gradient M(previous). Previous means the last optimizer iterate, not the initial condition or a time window. Spatial smoothing excludes time. Strength 0 disables correction; physical and corrected PDE diagnostics are reported separately. Existing networks remain replaceable.');note.setWordWrap(True);self.form.addRow(note)

    def change_scale_option(self,key,value):
        settings=deepcopy(self.config.scale_settings);settings[key]=value;self.change('scale_settings',settings)

    def expert_settings_fields(self):
        self.property_section('Expert PINN training')
        mode=QComboBox();mode.setObjectName('expert_balance_mode');mode.addItem('Gradient norm (recommended)','gradient');mode.addItem('NTK diagonal trace','ntk')
        mode.setCurrentIndex(mode.findData(self.config.expert_settings['balance_mode']));mode.currentIndexChanged.connect(lambda i,w=mode:self.change_expert_option('balance_mode',w.itemData(i)));self.form.addRow('Loss balancing',mode)
        specs=[('NTK sampled rows per set','ntk_points',1,256),('Time windows','windows',1,32),('Updates per window','window_steps',1,100000),('Causal time chunks','chunks',1,128),('Causal epsilon','causal_epsilon',0.,100.),
               ('Balance every (updates)','balance_every',1,100000),('EMA old-weight momentum','momentum',0.,.9999),
               ('Adam decay factor','decay_rate',.001,1.),('Adam decay steps','decay_steps',1,100000)]
        for label,key,low,high in specs:
            widget=QSpinBox() if key in ('ntk_points','windows','window_steps','chunks','balance_every','decay_steps') else QDoubleSpinBox()
            widget.setObjectName('expert_'+key);widget.setKeyboardTracking(False);widget.setRange(low,high)
            if isinstance(widget,QDoubleSpinBox):widget.setDecimals(4)
            widget.setValue(self.config.expert_settings[key])
            if key in ('windows','window_steps') and not self.config.is_time_dependent:widget.setEnabled(False)
            if key=='ntk_points' and self.config.expert_settings['balance_mode']!='ntk':widget.setEnabled(False)
            if key in ('chunks','causal_epsilon') and not self.config.is_time_dependent:widget.setEnabled(False)
            widget.valueChanged.connect(lambda value,k=key:self.change_expert_option(k,value))
            self.form.addRow(label,widget)
        note=QLabel('Margam name for the Expert’s Guide v1 pipeline. Random case samples refresh each update. Transient PDE counts divide into causal time chunks; steady cases omit causal/initial weighting. Mean MSE. NTK estimates traces from sampled rows per named set and costs extra Jacobian evaluations. Time windows transfer frozen final predictions; Adam/EMA/decay reset per window. Window edits set the total update budget. No Reynolds curriculum or sweeps.')
        note.setWordWrap(True);self.form.addRow(note)

    def change_expert_option(self,key,value):
        options=deepcopy(self.config.expert_settings);options[key]=value
        schedule=key in ('windows','window_steps')
        if schedule:self.undo_stack.beginMacro('Change time-window schedule')
        try:
            self.change('expert_settings',options)
            if schedule:self.change('iterations',min(100000,options['windows']*options['window_steps']))
        finally:
            if schedule:self.undo_stack.endMacro()
        if key=='balance_mode':self.selection_changed()

    def loss_formulation_field(self):
        choice=QComboBox();choice.setObjectName('loss_formulation')
        for key,label in LOSS_FORMULATIONS.items():choice.addItem(label,key)
        if self.config.method in ('expert','scale','gpinn','rba','inverse_burgers','dsgnar','fbpinn'):choice.model().item(choice.findData('integral')).setEnabled(False)
        choice.setCurrentIndex(choice.findData(self.config.loss_formulation))
        choice.currentIndexChanged.connect(lambda index:self.change('loss_formulation',choice.itemData(index)))
        self.form.addRow('Loss formulation',choice)
        note=QLabel('DSGNAR uses a weighted least-squares objective with adaptive condition weights. No integral quadrature or Adam update.' if self.config.method=='dsgnar' else 'FBPINN uses mean-squared residual and boundary losses across overlapping partition-of-unity subdomains. Integral quadrature is not implemented.' if self.config.method=='fbpinn' else 'RBA weights the scalar PDE residual with detached attention; raw PDE and attention-weighted PDE are recorded separately.' if self.config.method=='rba' else 'gPINN uses mean-squared residual/gradient losses; integral gradient quadrature is not implemented.' if self.config.method=='gpinn' else 'Scale-PINN uses mean-squared error; PDE is the corrected training residual. Physical PDE diagnostics are separate.' if self.config.method=='scale' else 'Expert PINN follows the paper mean-squared-error formulation.' if self.config.method=='expert' else 'Integral mode uses domain volume / boundary length and sums residual components. Point gauges use unit measure. Mean squared error remains the default.')
        note.setWordWrap(True);self.form.addRow(note)

    def change_sampling_score(self,value):
        settings=deepcopy(self.config.adaptive_sampling)
        settings.pop('field',None);settings.pop('score',None)
        if value=='field_gradient':settings.update(score=value,field=0)
        self.change('adaptive_sampling',settings)

    def change_sampling_option(self,key,value):
        settings=deepcopy(self.config.adaptive_sampling);settings[key]=value
        self.change('adaptive_sampling',settings)

    def property_section(self,title):
        heading=QLabel(title);heading.setObjectName('section_'+title.lower().replace(' ','_'))
        font=heading.font();font.setBold(True);heading.setFont(font)
        heading.setContentsMargins(0,10,0,2);self.form.addRow(heading)

    def attach_expression_helper(self,edit,*,target=False,allow_blank=True,blank_message='Blank: uses default preset',multi_field=False):
        coords=tuple(self.config.coordinate_names)
        fields=tuple(self.config.field_names)
        dimension=len(self.config.bounds[0])
        normals='nx, ny' if 'y' in coords else 'nx'
        if target:
            allowed=f"Allowed: {', '.join(coords)}, c, nu, pi, {normals}; sin/cos/exp/tanh/sqrt/abs"
        else:
            allowed=f"Allowed: {', '.join(coords)}, {', '.join(fields)}, c, nu, pi, {normals}; D(..), laplace(..), dn(..), sin/cos/exp/tanh/sqrt/abs"
        status=QLabel();status.setWordWrap(True)
        name=edit.objectName() or edit.property('search_key') or 'expression'
        status.setObjectName(name+'_status')
        def check_text(raw_text):
            text=raw_text.strip()
            if not text:
                if allow_blank:
                    status.setText(f'{blank_message} · {allowed}')
                    status.setProperty('expression_valid',True)
                    status.setStyleSheet('')
                else:
                    status.setText(f'Invalid: Expressions need 1–512 characters. · {allowed}')
                    status.setProperty('expression_valid',False)
                    status.setStyleSheet('color: #c94a4a;')
                return
            try:
                if multi_field:
                    parts=[p.strip() for p in text.split(';')]
                    if len(parts)!=len(fields):
                        raise ValueError(f'Provide {len(fields)} semicolon-separated expressions ({", ".join(fields)}).')
                    for part in parts:
                        Expression(part,dimension,target=target,fields=fields,coordinates=coords)
                else:
                    Expression(text,dimension,target=target,fields=fields,coordinates=coords)
            except ValueError as error:
                status.setText(f'Invalid: {error} · {allowed}')
                status.setProperty('expression_valid',False)
                status.setStyleSheet('color: #c94a4a;')
            else:
                status.setText(f'Valid expression · {allowed}')
                status.setProperty('expression_valid',True)
                status.setStyleSheet('')
        edit.textChanged.connect(check_text)
        check_text(edit.text())
        self.form.addRow(status)
        return status

    def field(self,label,attribute,kind='float',choices=None,minimum=-1000000,maximum=1000000):
        value=getattr(self.config,attribute)
        token=object()
        if kind=='choice':
            widget=QComboBox();widget.addItems(choices);widget.setCurrentText(str(value))
            if attribute=='sampling':
                for i,method in enumerate(choices):widget.setItemData(i,SAMPLERS[method],Qt.ItemDataRole.ToolTipRole)
            widget.currentTextChanged.connect(lambda text:self.change(attribute,text,token))
        elif kind=='int':
            widget=QSpinBox();widget.setKeyboardTracking(False);widget.setRange(int(minimum),int(maximum));widget.setValue(value)
            widget.valueChanged.connect(lambda number:self.change(attribute,number,token))
        else:
            widget=QDoubleSpinBox();widget.setKeyboardTracking(False);widget.setDecimals(6);widget.setRange(minimum,maximum);widget.setValue(value)
            widget.valueChanged.connect(lambda number:self.change(attribute,number,token))
        widget.setProperty('help_key',attribute);widget.setProperty('search_key',attribute)
        self.form.addRow(label,widget)
        return widget

    @Slot()
    def selection_changed(self):
        if not isValid(self.scene):
            return
        nodes=[i for i in self.scene.selectedItems() if isinstance(i,Node)]
        node=nodes[0] if len(nodes)==1 else None
        if node is not None and node.kind!='annotation':self.config=self.config_for_node(node)
        self.name.setText(node.title if node else ('Multiple blocks selected' if len(nodes)>1 else ''))
        self.update_clipboard_actions()
        self.open_output_action.setEnabled(node is not None and node.kind in OUTPUT_KINDS)
        self.detail.setText(node.detail if node else '')
        body=QWidget();self.form=HelpFormLayout(body,self,describe_block(node.kind) if node else '')
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        if node is not None and role(node.kind)=='pde':
            label=QLabel('PDE collocation: observed (x,t) locations shared with the data loss. Connect the same observation source to the inverse trainer.' if node.kind=='inverse_pde' else 'PDE collocation: '+{'interior':'interior only','boundary':'boundary only','both':'interior + boundary / initial points'}[self.config.pde_points]+'. Connect points to this block to choose where the residual is enforced.');label.setWordWrap(True);self.form.addRow(label)
        if node is not None:
            heading=QWidget();row=QHBoxLayout(heading);row.setContentsMargins(0,0,0,0);heading_label=QLabel(node.title);heading_label.setObjectName('block_heading');heading_label.setTextFormat(Qt.TextFormat.PlainText);row.addWidget(heading_label)
            info=QToolButton();info.setText('i');info.setAutoRaise(True);info.setObjectName('block_info');info.setAccessibleName('About '+node.title);info.clicked.connect(lambda:self.block_help(node));row.addWidget(info);row.addStretch();self.form.addRow(heading)
            capability=QLabel(describe_block(node.kind));capability.setWordWrap(True);self.form.addRow(capability)
        if node is not None:self.label_fields(node)
        if node is None:
            wires=[item for item in self.scene.selectedItems() if isinstance(item,Wire)]
            if len(wires)==1 and not nodes:
                from .graph_explanations import wire_text
                wire=wires[0];self.name.setText('Connection');self.detail.setText(wire.source.label+' → '+wire.target.label)
                note=QLabel(wire_text(wire));note.setWordWrap(True);note.setTextFormat(Qt.TextFormat.PlainText);self.form.addRow(note)
                for label,endpoint in [('Select source',wire.source.parentItem()),('Select destination',wire.target.parentItem())]:
                    button=QPushButton(label)
                    button.clicked.connect(lambda checked=False,identifier=endpoint.identifier:self.locate_block(identifier))
                    self.form.addRow(button)
                remove=QPushButton('Delete connection');remove.setObjectName('delete_connection_button')
                remove.setEnabled(not self.is_running() and not self.scene.locked and not self.project_workspace.busy)
                remove.clicked.connect(lambda checked=False,w=wire:self.delete_wire(w))
                self.form.addRow(remove)
            else:
                message=QLabel('Blank model: add geometry, samples, PDE, boundary conditions, a network and trainer from the library, or choose File → Examples.' if not self.scene.nodes() else 'Select a block to edit its settings.');message.setWordWrap(True);self.form.addRow(message)
        elif node.kind=='annotation':
            edit=QPlainTextEdit(node.settings.get('annotation_text',''));edit.setProperty('search_key','annotation_text');edit.setProperty('help_key','annotation_text');edit.setMinimumHeight(200)
            token=object()
            def update_note():
                text=edit.toPlainText()
                if len(text)>4096:
                    position=edit.textCursor().position();edit.blockSignals(True);edit.setPlainText(text[:4096]);cursor=edit.textCursor();cursor.setPosition(min(position,4096));edit.setTextCursor(cursor);edit.blockSignals(False)
                self.change_note(node,edit.toPlainText(),token)
            edit.textChanged.connect(update_note);self.form.addRow('Note text',edit)
            message=QLabel('Plain text · 4096 characters maximum · no numerical effect. Long notes are clipped on the canvas; the editor and tooltip show the full text.');message.setWordWrap(True);self.form.addRow(message)
        elif node.kind=='jorvik_geometry':self.jorvik_fields(node)
        elif node.kind=='domain':
            shape=QComboBox();shape.setProperty('search_key','shape')
            for key,label in [('Interval','Interval'),('Rectangle','Rectangle'),('Prepared2D','Prepared 2D points'),('SpaceTime1D','1D space–time'),('SpaceTime2D','2D space–time'),('Channel2D','2D channel / cylinder'),('ChannelTime2D','2D space–time channel / cylinder'),('Box3D','3D box'),('SpaceTime3D','3D space–time'),('SphereObstacle3D','3D box with sphere')]:shape.addItem(label,key)
            shape.setCurrentIndex(shape.findData(self.config.shape));shape.currentIndexChanged.connect(lambda index,w=shape:self.change('shape',w.itemData(index)))
            self.form.addRow('Domain',shape)
            self.field('x minimum','x_min');self.field('x maximum','x_max')
            if self.config.is_3d:
                self.field('y minimum','y_min');self.field('y maximum','y_max')
                self.field('z minimum','z_min');self.field('z maximum','z_max')
                if self.config.shape=='SpaceTime3D':
                    self.field('t start','t_min');self.field('t end','t_max')
                if self.config.shape=='SphereObstacle3D':
                    self.field('Sphere centre x','sphere_x');self.field('Sphere centre y','sphere_y');self.field('Sphere centre z','sphere_z')
                    self.field('Sphere radius','sphere_radius',minimum=.000001,maximum=100000)
            else:
                st_dim=len(self.config.spatial_time_bounds[0])
                if st_dim>=2:
                    self.field('t start' if self.config.shape=='SpaceTime1D' else 'y minimum','y_min');self.field('t end' if self.config.shape=='SpaceTime1D' else 'y maximum','y_max')
                if st_dim==3:
                    self.field('t start','t_min');self.field('t end','t_max')
                if self.config.has_obstacle:
                    self.field('Cylinder centre x','cylinder_x');self.field('Cylinder centre y','cylinder_y');self.field('Cylinder radius','cylinder_radius',minimum=.000001,maximum=100000)
            if self.config.shape in ('Interval','Rectangle','SpaceTime1D','Box3D','SpaceTime3D','SphereObstacle3D'):
                self.property_section('Continuous parametric axes')
                if self.config.parametric_axes:
                    for ax in self.config.parametric_axes:
                        row_w=QWidget();rl=QHBoxLayout(row_w);rl.setContentsMargins(0,0,0,0)
                        rl.addWidget(QLabel(f"{ax['name']} ∈ [{ax['min']:g}, {ax['max']:g}] (default {ax['default']:g})"),1)
                        rm=QPushButton('Remove');rm.setObjectName('remove_param_'+ax['name'])
                        rm.clicked.connect(lambda checked=False,name=ax['name']:self.remove_parametric_axis(name))
                        rl.addWidget(rm)
                        self.form.addRow('Parameter',row_w)
                else:
                    empty_p=QLabel('None (standard non-parametric domain).');empty_p.setWordWrap(True);self.form.addRow(empty_p)
                add_p=QPushButton('Add parameter axis…');add_p.setObjectName('add_parametric_axis');add_p.setProperty('search_key','parametric_axes')
                add_p.setEnabled(len(self.config.parametric_axes)<4)
                add_p.clicked.connect(self.prompt_add_parametric_axis)
                self.form.addRow(add_p)
            note=QLabel('Coordinate bounds for scaling and validation only. Prepared 2D uses supplied training and evaluation points; no rectangle is filled.' if self.config.shape=='Prepared2D' else 'Built-in meshless geometry. No external file or mesh is required.');note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='inverse_pde':self.inverse_settings_fields()
        elif node.kind=='observations':
            note=QLabel('Training observations: coordinates x,t and scalar measured u. The inverse PDE and data loss use these exact rows.\n'+self.dataset_label(self.config.interior_data));note.setWordWrap(True);self.form.addRow(note)
            button=QPushButton('Map / preview observations…');button.setProperty('search_key','interior_data');button.clicked.connect(self.edit_observations);self.form.addRow(button)
            if self.config.interior_data:
                clear=QPushButton('Clear observations');clear.clicked.connect(lambda:self.clear_point_data());self.form.addRow(clear)
        elif node.kind=='interior_data':
            source=self.config.interior_data
            note=QLabel(self.dataset_label(source));note.setWordWrap(True);self.form.addRow(note)
            button=QPushButton('Map / preview interior coordinates…');button.setProperty('search_key','interior_data');button.clicked.connect(lambda:self.edit_point_data());self.form.addRow(button)
            if source:
                clear=QPushButton('Clear interior source');clear.clicked.connect(lambda:self.clear_point_data());self.form.addRow(clear)
            note=QLabel('Fixed supplied coordinates; sampler counts and seeds do not resample these rows.');note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='boundary_data':
            choice=QComboBox();choice.setObjectName('imported_boundary_set')
            for name in self.config.boundary_data:choice.addItem(name)
            side=getattr(self,'boundary_side','')
            if side in self.config.boundary_data:choice.setCurrentText(side)
            side=choice.currentText()
            choice.currentTextChanged.connect(self.select_boundary_side);self.form.addRow('Named set',choice)
            add=QPushButton('Add named point set…');add.clicked.connect(self.add_boundary_data_set);self.form.addRow(add)
            if side:
                label=QLabel(self.dataset_label(self.config.boundary_data[side]));label.setWordWrap(True);self.form.addRow('Source',label)
                button=QPushButton('Map / preview this set…');button.setProperty('search_key','boundary_data');button.clicked.connect(lambda checked=False,name=side:self.edit_point_data(name));self.form.addRow(button)
                remove=QPushButton('Remove this set');remove.clicked.connect(lambda checked=False,name=side:self.clear_point_data(name));self.form.addRow(remove)
            note=QLabel('Each set maps coordinates, optional outward unit normals and optional scalar targets. Assign Dirichlet, Neumann or Custom in Boundary condition. Prepared 2D allows user-named sets; built-in domains retain their existing side names.');note.setWordWrap(True);self.form.addRow(note)
        elif role(node.kind)=='interior':
            if node.kind=='interior':
                imported=QPushButton('Map / preview prepared CSV or NPZ…');imported.setProperty('search_key','interior_data');imported.clicked.connect(lambda:self.edit_point_data());self.form.addRow(imported)
            if self.config.interior_data:
                label=QLabel(self.dataset_label(self.config.interior_data));label.setWordWrap(True);self.form.addRow('Imported source',label)
                clear=QPushButton('Use built-in sampler');clear.clicked.connect(lambda:self.clear_point_data());self.form.addRow(clear)
            self.field('Sampler','sampling','choice',choices=list(SAMPLERS))
            self.field('Point budget','points','int',minimum=1,maximum=100000)
            self.field('Seed','seed','int',minimum=0,maximum=2147483647)
            if node.kind in ('rar','importance'):
                self.property_section('Adaptive sampling schedule')
                specs=[('Update every (steps)','interval',1,100000),('Candidate points','candidates',1,100000),('Scoring chunk size','chunk',1,4096)]
                if node.kind=='rar':specs += [('Points added per update','batch',1,100000),('Maximum active points','maximum',1,100000)]
                else:specs += [('Score power','power',.1,4.),('Score probability fraction','mixture',0.,.99)]
                for label,key,low,high in specs:
                    widget=QDoubleSpinBox() if key in ('power','mixture') else QSpinBox()
                    widget.setObjectName('sampling_'+key);widget.setKeyboardTracking(False);widget.setRange(low,high)
                    if isinstance(widget,QDoubleSpinBox):widget.setDecimals(3)
                    widget.setValue(self.config.adaptive_sampling[key])
                    widget.valueChanged.connect(lambda value,k=key:self.change_sampling_option(k,value))
                    self.form.addRow(label,widget)
                if node.kind=='importance':
                    scoring=QComboBox();scoring.setObjectName('sampling_score')
                    scoring.addItem('PDE residual (RMS across equations)','residual')
                    scoring.addItem('Selected field gradient magnitude','field_gradient')
                    scoring.model().item(scoring.findData('field_gradient')).setEnabled(not self.config.is_time_dependent)
                    scoring.setCurrentIndex(scoring.findData(self.config.adaptive_sampling.get('score','residual')))
                    scoring.currentIndexChanged.connect(lambda index,widget=scoring:self.change_sampling_score(widget.itemData(index)))
                    self.form.addRow('Importance measure',scoring)
                    if self.config.adaptive_sampling.get('score')=='field_gradient':
                        field=QComboBox();field.setObjectName('sampling_field')
                        for index,name in enumerate(self.config.field_names):field.addItem(name,index)
                        field.setCurrentIndex(field.findData(self.config.adaptive_sampling.get('field',0)))
                        field.currentIndexChanged.connect(lambda index,widget=field:self.change_sampling_option('field',widget.itemData(index)))
                        self.form.addRow('Scoring field',field)
                    pool=QComboBox();pool.setObjectName('sampling_pool')
                    pool.addItem('Refresh candidates at each update','refresh');pool.addItem('Fixed seeded candidate pool','fixed')
                    pool.setCurrentIndex(pool.findData(self.config.adaptive_sampling.get('pool','refresh')))
                    pool.currentIndexChanged.connect(lambda index,widget=pool:self.change_sampling_option('pool',widget.itemData(index)))
                    self.form.addRow('Candidate pool',pool)
                note=QLabel('The trainer scores candidates after each completed interval. Field gradients use one selected output and spatial coordinates in their current units; steady domains only. Boundary points stay fixed. Rectangle preview shows initial points only. Supports baseline, hard-BC and LRA; SA point masks and imported interiors are not yet supported.')
                note.setWordWrap(True);self.form.addRow(note)
                inspect=QPushButton('Inspect retained PDE points…');inspect.clicked.connect(lambda checked=False,n=node:self.show_sample_points(n));self.form.addRow(inspect)
            note=QLabel('Rectangle grids use complete layers and may return fewer points than the budget. Actual counts appear on the block and preview.');note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='boundary' and (self.config.is_paper_case or self.config.pde_preset in ('kdv_1d','wave_1d')):
            note=QLabel('The initial point set supplies both displacement and velocity losses; endpoint sets enforce zero displacement. No final-time boundary.' if self.config.pde_preset=='wave_1d' else 'Named sets: '+', '.join(self.config.constraint_names)+'. Walls combine their individual open edges; the cylinder is sampled by angle. Periodic sets contain paired endpoint/edge coordinates.')
            note.setWordWrap(True);self.form.addRow(note)
            self.field('Points per set / edge','boundary_points','int',minimum=1,maximum=10000)
        elif node.kind=='boundary':
            if len(self.config.bounds[0])>=2:
                side_choice=QComboBox()
                for s in self.config.sides:side_choice.addItem(self.config.side_label(s),s)
                side=getattr(self,'boundary_side','left')
                if side not in self.config.sides:side=self.config.sides[0]
                side_choice.setCurrentIndex(side_choice.findData(side));side_choice.setObjectName('boundary_side')
                side_choice.currentIndexChanged.connect(lambda index,w=side_choice:self.select_boundary_side(w.itemData(index)))
                self.form.addRow('Named point set',side_choice)
                imported=QPushButton('Map / preview this set from CSV or NPZ…');imported.setProperty('search_key','boundary_data');imported.clicked.connect(lambda checked=False,s=side:self.edit_point_data(s));self.form.addRow(imported)
                if self.config.boundary_data.get(side):
                    label=QLabel(self.dataset_label(self.config.boundary_data[side]));label.setWordWrap(True);self.form.addRow('Imported source',label)
                    clear=QPushButton('Use built-in side sampler');clear.clicked.connect(lambda checked=False,s=side:self.clear_point_data(s));self.form.addRow(clear)
                recipe=self.config.boundary_recipe(side)
                method=QComboBox();method.addItems(list(SAMPLERS));method.setCurrentText(recipe.method)
                method.setObjectName('boundary_method')
                for i,key in enumerate(SAMPLERS):method.setItemData(i,SAMPLERS[key],Qt.ItemDataRole.ToolTipRole)
                method.currentTextChanged.connect(lambda value,s=side,t=object():self.change_boundary_sampling(s,'method',value,t))
                self.form.addRow('Sampler',method)
                count=QSpinBox();count.setKeyboardTracking(False);count.setRange(1,10000);count.setValue(recipe.points)
                count.setObjectName('boundary_count')
                count.valueChanged.connect(lambda value,s=side,t=object():self.change_boundary_sampling(s,'points',value,t))
                self.form.addRow('Points on this side',count)
                seed=QSpinBox();seed.setKeyboardTracking(False);seed.setRange(0,2147483647);seed.setValue(recipe.seed)
                seed.setObjectName('boundary_seed')
                seed.valueChanged.connect(lambda value,s=side,t=object():self.change_boundary_sampling(s,'seed',value,t))
                self.form.addRow('Seed',seed)
                note=QLabel('Each side has an independent recipe. All implemented side methods return exactly the selected count on that side. Grid points exclude corners. The seed is retained but unused for a grid. Interior settings do not change boundary recipes.')
            else:
                note=QLabel('Interval point sets are the left and right endpoints: one point each. Rectangle-side recipes are retained but do not apply to an interval.')
                for side in self.config.sides:
                    imported=QPushButton('Map '+side+' prepared point set…');imported.clicked.connect(lambda checked=False,s=side:self.edit_point_data(s));self.form.addRow(imported)
            note.setWordWrap(True);self.form.addRow(note)
            note=QLabel('Named point sets: '+', '.join(self.config.side_label(s) for s in self.config.sides)+'. Types and targets are assigned later in the Boundary condition block. Open Preview samples from the Rectangle block to inspect the combined samples.')
            note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='predefined_pde':
            choices=QComboBox()
            for identifier,preset in PREDEFINED_PDES.items():choices.addItem(preset.label,identifier)
            choices.setCurrentIndex(choices.findData(self.config.pde_preset));choices.setObjectName('predefined_pde_choice')
            choices.currentIndexChanged.connect(lambda index,w=choices:self.change('pde_preset',w.itemData(index)))
            self.form.addRow('Predefined PDE',choices)
            preset=PREDEFINED_PDES[self.config.pde_preset]
            equation=QLabel(preset.equation);equation.setWordWrap(True);self.form.addRow(equation)
            note=QLabel('Domains: '+', '.join('1D space–time' if shape=='SpaceTime1D' else shape for shape in preset.shapes)+'. Boundary conditions and reference values are configured separately. Use PDE residual for editable equations.');note.setWordWrap(True);self.form.addRow(note)
            if self.config.is_paper_case:
                key=self.config.pde_preset
                if key=='expert_cavity' and self.config.viscosity>0:self.form.addRow(QLabel(f'Re = |lid speed| × height / ν = {abs(self.config.bc_values["top"])*(self.config.y_max-self.config.y_min)/self.config.viscosity:g}'))
                if key in ('expert_advection','expert_ks','expert_allen_cahn'):self.field('Advection speed' if key=='expert_advection' else 'Nonlinear coefficient α' if key=='expert_ks' else 'Reaction coefficient','source')
                if key!='expert_advection':self.field('Second derivative coefficient β' if key=='expert_ks' else 'Viscosity / diffusion','viscosity',minimum=.000001,maximum=10000)
                if key=='expert_ks':self.field('Fourth derivative coefficient γ','fourth_order',minimum=.000001,maximum=10000)
            if self.config.pde_preset=='kdv_1d':self.field('Nonlinear coefficient c','source')
            if self.config.pde_preset=='wave_1d':self.field('Wave speed c','source',minimum=.000001,maximum=100000)
            if preset.forcing:
                self.field('Squared wavenumber k²' if self.config.pde_preset=='helmholtz' else 'Coefficient c','source')
                forcing=QLineEdit(self.config.pde_forcing);forcing.setMaxLength(384);forcing.setObjectName('predefined_forcing')
                forcing.editingFinished.connect(lambda e=forcing:self.change('pde_forcing',e.text().strip()))
                self.form.addRow('Forcing f',forcing)
                self.attach_expression_helper(forcing,target=True,allow_blank=False)
            if self.config.pde_preset in ('advection_diffusion_1d','incompressible_2d','burgers_1d','kdv_1d'):
                self.field('Dispersion ν' if self.config.pde_preset=='kdv_1d' else 'Diffusivity / viscosity ν','viscosity',minimum=.000001,maximum=100000)
        elif node.kind=='pde':
            physics=QComboBox();physics.addItem('Scalar residual','scalar');physics.addItem('Steady incompressible 2D flow','incompressible_2d')
            physics.setCurrentIndex(max(0,physics.findData(self.config.physics)))
            physics.currentIndexChanged.connect(lambda index,w=physics:self.change('physics',w.itemData(index)))
            self.form.addRow('Physics',physics)
            if self.config.physics=='incompressible_2d':
                self.form.addRow(QLabel('Fields: u, v, p · steady, density-normalised pressure\nMomentum x / y and incompressibility; no physical time axis.'))
                self.field('Kinematic viscosity ν','viscosity',minimum=.000001,maximum=100000)
                self.field('Optional coefficient c','source')
                for index,label in enumerate(('Momentum x = 0','Momentum y = 0','Continuity = 0')):
                    edit=QLineEdit(self.config.flow_residuals[index]);edit.setObjectName('flow_residual_'+str(index))
                    edit.editingFinished.connect(lambda i=index,e=edit:self.change_flow_residual(i,e.text().strip()))
                    self.form.addRow(label,edit)
                    self.attach_expression_helper(edit,target=False,allow_blank=False)
            else:
                note=QLabel('1D space–time scalar residual: use x,t and an explicit time-dependent equation. No default final-time condition.' if self.config.is_time_dependent else 'Poisson preset: Δu + c = 0\nUnknown: scalar field u\n1D: uₓₓ + c = 0\n2D: uₓₓ + uᵧᵧ + c = 0');note.setWordWrap(True);self.form.addRow(note)
                self.field('Constant c','source')
                edit=QLineEdit(self.config.pde_expression);edit.setObjectName('pde_expression')
                edit.setPlaceholderText('Blank: Poisson preset; e.g. laplace(u) + c')
                edit.editingFinished.connect(lambda e=edit:self.change('pde_expression',e.text().strip()))
                self.form.addRow('Residual = 0',edit)
                self.attach_expression_helper(edit,target=False,allow_blank=not self.config.is_time_dependent,blank_message='Blank: Poisson preset')
                note=QLabel('Scalar expressions: '+', '.join(self.config.coordinate_names)+', u, c, nu, pi; D(u,x), '+('D(u,t), ' if self.config.is_time_dependent else '')+'laplace(u), sin/cos/exp/tanh/sqrt/abs. Laplacian is spatial only. Arithmetic only; no Python code. Additional pointwise PDE inputs remain future work.');note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='bc' and (self.config.is_paper_case or self.config.pde_preset in ('kdv_1d','wave_1d')):
            from ..templates.expert_examples import condition_description
            from ..templates.wave import DESCRIPTION
            note=QLabel(DESCRIPTION if self.config.pde_preset=='wave_1d' else 'Initial: cos(πx). Periodic solution, first and second spatial derivatives; no final-time condition.' if self.config.pde_preset=='kdv_1d' else condition_description(self.config));note.setWordWrap(True);self.form.addRow(note)
            if self.config.pde_preset in ('expert_stokes','expert_cylinder','expert_cavity'):
                side='top' if self.config.pde_preset=='expert_cavity' else 'left'
                speed=QDoubleSpinBox();speed.setRange(0.,100000.);speed.setDecimals(5);speed.setValue(self.config.bc_values[side]);speed.valueChanged.connect(lambda value,s=side:self.change_bc(s,'value',value));self.form.addRow('Lid speed' if side=='top' else 'Maximum inlet speed',speed)
            for name in self.config.constraint_names:self.boundary_coefficient_field(name)
            if self.config.pde_preset=='expert_cylinder':self.field('Inlet startup time','startup_time',minimum=.000001,maximum=100000)
        elif node.kind=='bc':
            if self.config.physics=='incompressible_2d':
                side=getattr(self,'flow_bc_side','left');choice=QComboBox();choice.addItems(list(self.config.sides));choice.setCurrentText(side)
                choice.currentTextChanged.connect(self.select_flow_side);self.form.addRow('Boundary set',choice)
                for field in ('u','v','p'):
                    spec=self.config.flow_boundary[side].get(field,{'type':'None','target':'0','operator':''})
                    kind=QComboBox();kind.addItems(['None','Dirichlet','Neumann','Custom']);kind.setCurrentText(spec['type'])
                    kind.setProperty('search_key','flow_'+side+'_'+field+'_type')
                    kind.currentTextChanged.connect(lambda value,s=side,f=field:self.change_flow_boundary(s,f,'type',value));self.form.addRow(field+' type',kind)
                    for key,label in [('target',' target expression'),('operator',' Custom operator')]:
                        edit=QLineEdit(spec[key]);edit.setObjectName('flow_'+side+'_'+field+'_'+key)
                        edit.editingFinished.connect(lambda s=side,f=field,k=key,e=edit:self.change_flow_boundary(s,f,k,e.text().strip()))
                        self.form.addRow(field+label,edit)
                        self.attach_expression_helper(edit,target=(key=='target'),allow_blank=True,blank_message='Blank: 0' if key=='target' else 'Blank: unused unless Custom')
                for name in self.config.constraint_names:
                    if name.startswith(side+':'):self.boundary_coefficient_field(name)
                for index,label in enumerate(('Gauge x','Gauge y')):
                    spin=QDoubleSpinBox();spin.setProperty('search_key','pressure_point_'+str(index));spin.setDecimals(6);spin.setRange(-1000000,1000000);spin.setValue(self.config.pressure_point[index]);spin.setKeyboardTracking(False)
                    spin.valueChanged.connect(lambda value,i=index:self.change_pressure_point(i,value));self.form.addRow(label,spin)
                self.field('Pressure gauge p','pressure_value');self.field('Gauge loss weight','pressure_weight',minimum=.000001,maximum=100000)
                self.boundary_coefficient_field('pressure_gauge')
                note=QLabel('Each velocity component needs a Dirichlet anchor. Pressure has one explicit point gauge. None leaves a component unconstrained on this set. Target expressions use coordinates; Custom operators can use u, v, p and dn(...).');note.setWordWrap(True);self.form.addRow(note)
            else:
                for side in self.config.sides:
                    row=QWidget();layout=QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
                    combo=QComboBox();combo.addItems(['Dirichlet','Neumann','Custom']);combo.setCurrentText(self.config.bc_types.get(side,'Dirichlet'))
                    value=QDoubleSpinBox();value.setKeyboardTracking(False);value.setDecimals(5);value.setRange(-100000,100000);value.setValue(self.config.bc_values.get(side,0.))
                    mapped_values=self.config.boundary_data.get(side,{}).get('values','')
                    value.setEnabled(not mapped_values)
                    combo.setProperty('search_key','bc_types.'+side);value.setProperty('search_key','bc_values.'+side)
                    combo.currentTextChanged.connect(lambda text,s=side,t=object():self.change_bc(s,'type',text,t))
                    value.valueChanged.connect(lambda number,s=side,t=object():self.change_bc(s,'value',number,t))
                    layout.addWidget(combo);layout.addWidget(value);self.form.addRow(self.config.side_label(side).capitalize(),row)
                    self.boundary_coefficient_field(self.config.constraint_name(side))
                    if mapped_values:self.form.addRow(self.config.side_label(side)+' target source',QLabel('Imported values: '+mapped_values))
                    target=QLineEdit(self.config.bc_targets.get(side,''));target.setObjectName(side+'_target_expression')
                    target.setProperty('search_key','bc_targets.'+side)
                    target.setPlaceholderText('Blank: constant target above; e.g. x*(1-x)')
                    target.editingFinished.connect(lambda s=side,e=target:self.change_bc_expression(s,'bc_targets',e.text().strip()))
                    self.form.addRow(self.config.side_label(side)+' target expression',target)
                    self.attach_expression_helper(target,target=True,allow_blank=True,blank_message='Blank: constant target above')
                    operator=QLineEdit(self.config.bc_operators.get(side,''));operator.setObjectName(side+'_operator_expression')
                    operator.setProperty('search_key','bc_operators.'+side)
                    operator.setPlaceholderText('Custom only: e.g. u + dn(u)')
                    operator.editingFinished.connect(lambda s=side,e=operator:self.change_bc_expression(s,'bc_operators',e.text().strip()))
                    self.form.addRow(self.config.side_label(side)+' custom operator',operator)
                    self.attach_expression_helper(operator,target=False,allow_blank=(self.config.bc_types.get(side)!='Custom'),blank_message='Blank: unused unless Custom')
                note=QLabel('Dirichlet: u = target.\nNeumann: ∂u/∂n = target (outward normal), not conductivity-scaled flux.\nAdjacent Dirichlet values must agree at shared rectangle corners. At least one Dirichlet side is required.');note.setWordWrap(True);self.form.addRow(note)
        elif node.kind=='network':
            architecture=QComboBox();architecture.setObjectName('network_architecture')
            for identifier,label in NETWORK_NAMES.items():architecture.addItem(label,identifier)
            architecture.setCurrentIndex(architecture.findData(self.config.network_type))
            architecture.currentIndexChanged.connect(lambda index,w=architecture:self.change_network_type(w.itemData(index)))
            self.form.addRow('Architecture',architecture)
            note=QLabel('Affine coordinate expressions → trainable sine features → trunk. Physical units by default; normalization is optional. Projection weights and bias train with the network.' if self.config.network_type=='affine_fourier' else 'Pointwise coordinates → fields · fixed domain scaling. No neural operators. Changing architecture resets its options; trainer settings stay separate.');note.setWordWrap(True);self.form.addRow(note)
            self.network_option_fields()
            edit=QLineEdit(', '.join(map(str,self.config.layers)))
            edit.setPlaceholderText('16, 16')
            token=object()
            edit.textChanged.connect(lambda text:self.change_layers(text,token))
            edit.setProperty('search_key','layers')
            self.form.addRow('Hidden layers',edit)
            if len(self.config.field_names)>1:self.form.addRow(QLabel('Coordinates: '+', '.join(self.config.coordinate_names)+' · outputs: '+', '.join(self.config.field_names)))
            self.field('Network seed','network_seed','int',minimum=0,maximum=2147483647)
        elif node.kind in COMPACT_RECIPES:
            recipe=COMPACT_RECIPES[node.kind]
            note=QLabel(recipe.NAME+(' · sketched Gauss–Newton' if self.config.method=='dsgnar' else ' · full-batch Adam')+'\nNetwork and loss settings are retained inside. Double-click or expand to edit the components.');note.setWordWrap(True);self.form.addRow(note)
            self.property_section('PINN method')
            self.form.addRow(QLabel(recipe.NAME))
            if node.kind=='inverse_recipe':
                self.field('PDE weight','pde_weight',minimum=.000001,maximum=100000)
                self.field('Observation weight','boundary_weight',minimum=.000001,maximum=100000).setProperty('help_key','inverse_observation_weight')
                button=QPushButton('Learned coefficients…');button.clicked.connect(self.show_inverse_parameters);self.form.addRow(button)
            if node.kind=='scale_recipe':self.scale_settings_fields()
            if node.kind=='expert_recipe':self.expert_settings_fields()
            self.loss_formulation_field()
            for attribute in recipe.EXPOSED:
                if attribute=='lra_alpha':self.field('EMA new-estimate fraction','lra_alpha',minimum=.001,maximum=1)
                elif attribute=='lra_interval':self.field('Balance every (updates)','lra_interval','int',minimum=1,maximum=100000)
            if self.config.method=='dsgnar':self.dsgnar_settings_fields()
            if self.config.method=='fbpinn':self.fbpinn_settings_fields()
            if self.config.method=='rba':self.rba_settings_fields()
            if self.config.method=='gpinn':self.gpinn_settings_fields()
            self.property_section('Optimisation')
            if self.config.method=='dsgnar':self.form.addRow('Network optimiser',QLabel('DSGNAR · SVD trust-region'))
            else:
                self.form.addRow('Network optimiser',QLabel('Adam · descent'))
                self.field('Adam learning rate','lr',minimum=.000001,maximum=1)
            if 'sa_lr' in recipe.EXPOSED:
                self.form.addRow('Mask optimiser',QLabel('Adam · ascent'))
                self.field('Mask Adam learning rate','sa_lr',minimum=.000001,maximum=1)
            self.property_section('Trainer')
            self.field('Attempt budget' if self.config.method=='dsgnar' else 'Training updates','iterations','int',minimum=1,maximum=100000).setProperty('help_key','dsgnar_attempts' if self.config.method=='dsgnar' else 'iterations')
            self.form.addRow('Execution device',QLabel(('GPU' if self.execution_device()=='cuda' else 'CPU')+' · application Device menu'))
            button=QPushButton('Expand into components');button.clicked.connect(lambda checked=False,n=node:self.expand_recipe(n));self.form.addRow(button)
        elif node.kind in TRAINER_RECIPES:
            self.property_section('PINN method')
            variant=QComboBox()
            for key,label in [('baseline','Baseline PINN'),('hard_dirichlet','Hard Dirichlet PINN')]:variant.addItem(label,key)
            if node.kind=='inverse_method':variant.addItem('Inverse Burgers PINN','inverse_burgers');variant.setEnabled(False)
            if node.kind=='sa_method':variant.addItem('Self-adaptive PINN','self_adaptive');variant.setEnabled(False)
            if node.kind=='dsgnar_method':variant.addItem('DSGNAR PINN','dsgnar');variant.setEnabled(False)
            if node.kind=='fbpinn_method':variant.addItem('Finite Basis PINN','fbpinn');variant.setEnabled(False)
            if node.kind=='rba_method':variant.addItem('Residual-based attention PINN','rba');variant.setEnabled(False)
            if node.kind=='gpinn_method':variant.addItem('Gradient-enhanced PINN','gpinn');variant.setEnabled(False)
            if node.kind=='scale_method':variant.addItem('Scale-PINN','scale');variant.setEnabled(False)
            if node.kind=='expert_method':variant.addItem('Expert PINN','expert');variant.setEnabled(False)
            if node.kind=='lra_method':variant.addItem('Learning-rate annealing PINN','lra');variant.setEnabled(False)
            variant.setCurrentIndex(max(0,variant.findData(self.config.method)))
            if self.config.physics=='incompressible_2d':variant.model().item(1).setEnabled(False)
            variant.currentIndexChanged.connect(lambda index,v=variant:self.change('method',v.itemData(index)))
            variant.setProperty('search_key','method')
            self.form.addRow('Method variant',variant)
            if node.kind=='scale_method':self.scale_settings_fields()
            if node.kind=='expert_method':self.expert_settings_fields()
            if node.kind=='lra_method':
                self.form.addRow(QLabel('LRA · max PDE / mean constraint gradients\nScalar loss balancing; no base-rate decay'))
                self.field('EMA new-estimate fraction','lra_alpha',minimum=.001,maximum=1)
                self.field('Balance every (updates)','lra_interval','int',minimum=1,maximum=100000)
                self.field('Coefficient cap','lra_max',minimum=1,maximum=1e12)
                epsilon=QLineEdit(format(self.config.lra_epsilon,'.6g'));epsilon.setObjectName('lra_epsilon')
                epsilon.editingFinished.connect(lambda w=epsilon:self.change_lra_epsilon(w.text()))
                self.form.addRow('Gradient floor',epsilon)
                note=QLabel('One scalar per constraint term. Alpha weights the new estimate. Raw gradient denominator, before LRA weighting; tiny constraint gradients hold the prior coefficient. Existing architecture is unchanged.');note.setWordWrap(True);self.form.addRow(note)
            if node.kind=='sa_method':
                self.form.addRow(QLabel('Self-adaptive PINN · squared per-point masks\nNetwork Adam descent / mask Adam ascent'))
                self.field('Initial mask weight','sa_initial',minimum=.000001,maximum=1000000)
                self.field('Maximum mask weight','sa_max',minimum=.000001,maximum=1000000)
                adaptive=QCheckBox('Adapt boundary/constraint weights');adaptive.setChecked(self.config.sa_boundary);adaptive.setProperty('search_key','sa_boundary')
                adaptive.toggled.connect(lambda value:self.change('sa_boundary',value));self.form.addRow(adaptive)
                note=QLabel('PDE weights always adapt. Fixed points, squared mask; no L-BFGS/resampling. Individual terms show unmasked loss; total uses adaptive masks and may increase.');note.setWordWrap(True);self.form.addRow(note)
            self.loss_formulation_field()
            self.field('PDE weight','pde_weight',minimum=.000001,maximum=100000)
            weight=self.field('Observation weight' if node.kind=='inverse_method' else 'Mean BC weight','boundary_weight',minimum=.000001,maximum=100000)
            if node.kind=='inverse_method':weight.setProperty('help_key','inverse_observation_weight')
            if node.kind=='inverse_method':
                button=QPushButton('Learned coefficients…');button.clicked.connect(self.show_inverse_parameters);self.form.addRow(button)
            if self.config.method=='dsgnar':self.dsgnar_settings_fields()
            if self.config.method=='fbpinn':self.fbpinn_settings_fields()
            if self.config.method=='rba':self.rba_settings_fields()
            if self.config.method=='gpinn':self.gpinn_settings_fields()
            self.property_section('Optimisation')
            if self.config.method=='dsgnar':self.form.addRow('Network optimiser',QLabel('DSGNAR · SVD trust-region'))
            else:
                self.form.addRow('Network optimiser',QLabel('Adam · descent'))
                self.field('Adam learning rate','lr',minimum=.000001,maximum=1)
            if node.kind=='sa_method':
                self.form.addRow('Mask optimiser',QLabel('Adam · ascent'))
                self.field('Mask Adam learning rate','sa_lr',minimum=.000001,maximum=1)
            self.property_section('Trainer')
            self.form.addRow(QLabel('Rejected steps count toward the attempt budget; minimum radius stops early.' if self.config.method=='dsgnar' else 'Full-batch updates'))
            self.field('Attempt budget' if self.config.method=='dsgnar' else 'Training updates','iterations','int',minimum=1,maximum=100000).setProperty('help_key','dsgnar_attempts' if self.config.method=='dsgnar' else 'iterations')
            self.form.addRow('Execution device',QLabel(('GPU' if self.execution_device()=='cuda' else 'CPU')+' · application Device menu'))
            self.form.addRow(QLabel('Stop requests are checked every 25 updates.'))
        elif node.kind in OUTPUT_KINDS:
            enabled=QCheckBox('Include this output in runs');enabled.setObjectName('output_enabled')
            enabled.setProperty('search_key','output_enabled');enabled.setProperty('help_key','output_enabled')
            enabled.setChecked(output_enabled(node));enabled.toggled.connect(lambda value,n=node:self.set_output_enabled(n,value))
            self.form.addRow('Output enabled',enabled)
            if not output_enabled(node):
                note=QLabel('Disabled: no recording, evaluation or export request. Wiring is retained. Enable before opening or evaluating this output.');note.setWordWrap(True);self.form.addRow(note)
            if node.kind=='monitor':
                count=QSpinBox();count.setKeyboardTracking(False);count.setRange(25,100000);count.setValue(node.settings['history_limit'])
                count.valueChanged.connect(lambda value,n=node,t=object():self.change_output(n,'history_limit',value,t))
                count.setProperty('search_key','history_limit')
                self.form.addRow('Retained updates',count)
                text='Connect PINN method → monitor to record losses. Closing the view does not stop recording. Removing the block removes the request.'
            else:
                count=QSpinBox();count.setKeyboardTracking(False);count.setRange(2,201);count.setValue(node.settings['resolution'])
                count.valueChanged.connect(lambda value,n=node,t=object():self.change_output(n,'resolution',value,t))
                supplied=any(w.target.parentItem() is node and w.target.name in ('points','comparison') for w in self.scene.wires)
                count.setEnabled(not supplied)
                count.setProperty('search_key','resolution')
                self.form.addRow('Evaluation points / axis',count)
                if supplied:self.form.addRow(QLabel('Uses connected supplied/comparison rows; per-axis resolution is ignored.'))
                text='Connect a trainer or recipe; optionally connect Evaluation points. No reference or error metric is assumed.' if node.kind=='solution' else 'Connect a trainer/recipe and an explicit Reference or Reference data source; optionally connect Evaluation points. The comparison can feed an export block.'
            if node.kind=='paraview':text='Connect a trainer/recipe with optional Evaluation points, OR connect Comparison for reference/error fields. Regular grids use VTI; supplied points use VTU vertices. Transient results use physical-time PVD frames. Choose a filename explicitly.'
            if node.kind=='export':text='Connect a trainer/recipe with optional Evaluation points, OR connect Comparison for reference/error columns. Supplied rows preserve order and IDs. Export CSV explicitly after training or Evaluate outputs.'
            note=QLabel(text);note.setWordWrap(True);self.form.addRow(note)
            button=QPushButton('Export CSV…' if node.kind=='export' else 'Export ParaView…' if node.kind=='paraview' else 'Open view');button.clicked.connect(lambda checked=False,n=node:self.open_block(n))
            button.setEnabled(output_enabled(node));self.form.addRow(button)
            if node.kind=='comparison':
                metrics=QPushButton('Error norms…');metrics.setEnabled(output_enabled(node));metrics.clicked.connect(lambda checked=False,n=node:self.show_error_norms(n));self.form.addRow(metrics)
        elif node.kind in ('evaluation_points','reference_data'):
            source=node.settings.get('source_data',{});note=QLabel('Coordinates: '+', '.join(self.config.coordinate_names)+(' · fields: '+', '.join(self.config.field_names) if node.kind=='reference_data' else '')+'\n'+self.dataset_label(source));note.setWordWrap(True);self.form.addRow(note)
            button=QPushButton('Map / preview reference data…' if node.kind=='reference_data' else 'Map / preview evaluation points…');button.setProperty('search_key','source_data');button.clicked.connect(lambda checked=False,n=node:self.edit_evaluation_data(n));self.form.addRow(button)
            if source:
                clear=QPushButton('Clear source');clear.clicked.connect(lambda checked=False,n=node:self.forget_dataset_source(n,'source_data',lambda:self.change_output(n,'source_data',{})));self.form.addRow(clear)
        elif node.kind=='reference':
            expression=QLineEdit(node.settings.get('reference_expression',''));expression.setObjectName('reference_expression');expression.setProperty('search_key','reference_expression')
            expression.setPlaceholderText('Blank: preset; e.g. y; 0; 0' if self.config.physics=='incompressible_2d' else 'Blank: preset; e.g. x*(1-x)')
            expression.editingFinished.connect(lambda n=node,e=expression:self.change_output(n,'reference_expression',e.text().strip()))
            self.form.addRow('Reference expression',expression)
            self.attach_expression_helper(expression,target=True,allow_blank=True,blank_message='Blank: built-in reference preset',multi_field=(len(self.config.field_names)>1))
            imported=QPushButton('Map / preview imported reference values…');imported.clicked.connect(lambda checked=False,n=node:self.edit_point_data(reference=n));self.form.addRow(imported)
            if node.settings.get('reference_data'):
                source_label=QLabel(self.dataset_label(node.settings['reference_data']));source_label.setWordWrap(True);self.form.addRow(source_label)
                clear=QPushButton('Clear imported reference');clear.clicked.connect(lambda checked=False,n=node:self.clear_point_data(reference=n));self.form.addRow(clear)
            note=QLabel('Explicit Poisson reference: analytical for intervals; 40 odd sine modes per axis for rectangles with equal constant Dirichlet edges. The rectangle reference is truncated, not an exact closed-form value. Connect it to Comparison; ordinary plots never evaluate it.');note.setWordWrap(True);self.form.addRow(note)
        old=self.property_scroll.takeWidget()
        if old is not None:old.deleteLater()
        self.property_scroll.setWidget(body)
        self.property_scroll.setEnabled(not self.is_running())

    def select_boundary_side(self,side):
        self.boundary_side=side
        self.selection_changed()

    def change_boundary_sampling(self,side,attribute,value,edit_token=None):
        recipe=self.config.boundary_recipe(side)
        updated=replace(recipe,**{attribute:value})
        if recipe==updated:return
        recipes=deepcopy(self.config.boundary_sampling);recipes[side]=updated
        self.change('boundary_sampling',recipes,edit_token)

    def change_flow_residual(self,index,text):
        values=list(self.config.flow_residuals);values[index]=text;self.change('flow_residuals',tuple(values))

    def select_flow_side(self,side):
        self.flow_bc_side=side;self.selection_changed()

    def change_flow_boundary(self,side,field,key,value):
        values=deepcopy(self.config.flow_boundary)
        values[side].setdefault(field,{'type':'None','target':'0','operator':''})[key]=value
        self.change('flow_boundary',values)

    def change_pressure_point(self,index,value):
        point=list(self.config.pressure_point);point[index]=value;self.change('pressure_point',tuple(point))

    def boundary_coefficient_field(self,name):
        spin=QDoubleSpinBox();spin.setObjectName('boundary_coefficient_'+name)
        spin.setProperty('help_key','boundary_coefficient')
        spin.setRange(.000001,1000000.);spin.setDecimals(6);spin.setKeyboardTracking(False)
        spin.setValue(self.config.bc_weights.get(name,1.))
        token=object()
        spin.valueChanged.connect(lambda value,n=name,t=token:self.change_boundary_coefficient(n,value,t))
        self.form.addRow(name+' loss coefficient',spin)

    def change_boundary_coefficient(self,name,value,edit_token=None):
        coefficients=deepcopy(self.config.bc_weights)
        if value==1.:coefficients.pop(name,None)
        else:coefficients[name]=value
        self.change('bc_weights',coefficients,edit_token)

    def change_bc_expression(self,side,attribute,text):
        values=deepcopy(getattr(self.config,attribute))
        if text:values[side]=text
        else:values.pop(side,None)
        self.change(attribute,values)

    def change_bc(self,side,kind,value,edit_token=None):
        attribute='bc_types' if kind=='type' else 'bc_values'
        values=deepcopy(getattr(self.config,attribute));values[side]=value
        self.change(attribute,values,edit_token)

    def show_rba_summary(self):
        model=self.last_run.model if self.last_run is not None else None
        if model is not None and hasattr(model,'attention_summary'):summary=model.attention_summary()
        else:
            state=self.loaded_checkpoint
            if not state or 'rba' not in state:self.statusBar().showMessage('Train or reopen an RBA run first.');return
            weights=state['rba']['attention'];settings=state['rba']['settings']['settings']
            summary=dict(step=state['iter'],minimum=weights.min().item(),mean=weights.mean().item(),maximum=weights.max().item(),asymptotic_bound=settings['rate']/(1-settings['decay']),weighted_pde=state['loss_history'][-1]['pde_weighted'] if state['loss_history'] else None)
        QMessageBox.information(self,'RBA attention statistics','\n'.join(f'{key}: {value}' for key,value in summary.items()))

    def dsgnar_settings_fields(self):
        self.property_section('DSGNAR controls')
        from ..components.dsgnar_config import dsgnar_defaults
        integers={'sketch_size':('Sketch size',1,4096),'hashes':('CountSketch hashes',1,8),'batch_size':('Jacobian batch rows',1,256),'probes':('Radius probes',3,32),'history_window':('Stage-switch history',3,1000),'stage_grace':('Stage-switch grace attempts',0,100000),'seed':('Sketch seed',0,2**31-1)}
        labels={'initial_radius':'Initial radius','min_radius':'Minimum radius','max_radius':'Maximum radius','target_ratio':'First-stage target ratio','stage2_ratio':'Second-stage target ratio','reweight_exponent':'Reweighting exponent'}
        for key in dsgnar_defaults():
            if key=='precision':
                widget=QComboBox();widget.addItem('Double precision (float64)','float64');widget.addItem('Single precision (float32)','float32');widget.setCurrentIndex(widget.findData(self.config.dsgnar_settings[key]))
                widget.currentIndexChanged.connect(lambda i,w=widget:self.change_dsgnar_setting('precision',w.itemData(i)))
            elif key=='min_radius':
                widget=QLineEdit(format(self.config.dsgnar_settings[key],'.12g'))
                widget.editingFinished.connect(lambda w=widget:self.change_dsgnar_radius(w.text()))
            elif key in integers:
                label,low,high=integers[key];widget=QSpinBox();widget.setRange(low,high);widget.setKeyboardTracking(False);widget.setValue(self.config.dsgnar_settings.get(key,0))
                widget.valueChanged.connect(lambda value,k=key:self.change_dsgnar_setting(k,value))
            else:
                widget=QDoubleSpinBox();widget.setDecimals(10);widget.setRange(0 if key=='reweight_exponent' else 1e-10,1 if 'ratio' in key or key=='reweight_exponent' else 1e8);widget.setKeyboardTracking(False);widget.setValue(self.config.dsgnar_settings.get(key,0))
                widget.valueChanged.connect(lambda value,k=key:self.change_dsgnar_setting(k,value))
            widget.setObjectName('dsgnar_'+key);self.form.addRow('Precision' if key=='precision' else integers[key][0] if key in integers else labels[key],widget)
        button=QPushButton('Step diagnostics…');button.clicked.connect(self.show_dsgnar_summary);self.form.addRow(button)

    def change_dsgnar_radius(self,text):
        import math
        try:
            value=float(text)
            if not math.isfinite(value) or value<=0:raise ValueError()
        except ValueError:
            self.statusBar().showMessage('Minimum radius must be a finite positive number.');return
        self.change_dsgnar_setting('min_radius',value)

    def change_dsgnar_setting(self,key,value):
        settings=deepcopy(self.config.dsgnar_settings);settings[key]=value;self.change('dsgnar_settings',settings)

    def show_dsgnar_summary(self):
        state=self.last_run.model.training_state() if self.last_run is not None and self.last_run.model is not None and not self.is_running() else self.loaded_checkpoint if not self.is_running() else None
        if not state or 'dsgnar' not in state:self.statusBar().showMessage('Train or reopen a DSGNAR run first.');return
        payload=state['dsgnar'];rows=payload['diagnostics']
        text=f"Attempts: {len(rows)} · accepted: {sum(row['accepted'] for row in rows)}\nNext radius: {payload['radius']:.6g} · target ratio: {payload['target_ratio']:.6g}\nMinimum-radius stop: {payload['converged']}\nCondition weights: {payload['weights']}"
        if rows:
            last=rows[-1];text+=f"\nLast ratio: {last['ratio']:.6g} · regularization: {last['regularization']:.6g}\nObjective: {last['objective_before']:.6g} → {last['objective_after']:.6g}"
        QMessageBox.information(self,'DSGNAR step diagnostics',text)

    def _fbpinn_detail(self,c,*,compact):
        from ..components.fbpinn_config import active_subdomain_counts
        grid='×'.join(map(str,active_subdomain_counts(c)))
        s=c.fbpinn_settings
        if compact:
            tag=' · ML' if s['multilevel'] else ' · prog' if s['schedule']=='progressive' else ''
            return f'FBPINN · {grid}{tag} · {c.iterations} steps'
        mode='Progressive' if s['schedule']=='progressive' else '2-level' if s['multilevel'] else '1-level'
        return f'{mode} · {grid} · w={s["overlap"]:g}'

    def fbpinn_settings_fields(self):
        from ..components.fbpinn_config import spatial_time_axes,active_subdomain_counts,total_subdomains,total_networks
        self.property_section('Finite Basis domain decomposition')
        s=self.config.fbpinn_settings
        axes=spatial_time_axes(self.config)
        for axis in ('x','y','z','t'):
            key='subdomains_'+axis
            widget=QSpinBox();widget.setRange(1,32);widget.setKeyboardTracking(False);widget.setValue(s[key]);widget.setObjectName('fbpinn_'+key)
            widget.setEnabled(axis in axes)
            widget.valueChanged.connect(lambda value,name=key:self.change_fbpinn_setting(name,value))
            self.form.addRow(f'Subdomains ({axis})',widget)
        overlap=QDoubleSpinBox();overlap.setDecimals(4);overlap.setSingleStep(.1);overlap.setRange(1.05,3.);overlap.setKeyboardTracking(False);overlap.setValue(s['overlap']);overlap.setObjectName('fbpinn_overlap')
        overlap.valueChanged.connect(lambda value:self.change_fbpinn_setting('overlap',value));self.form.addRow('Overlap factor w',overlap)
        window=QComboBox();window.setObjectName('fbpinn_window')
        window.addItem('Cosine squared (C2 compact)','cosine_sq')
        window.addItem('Smooth sigmoid (C∞, Moseley Eq. 11)','smooth_sigmoid')
        window.addItem('Raised cosine (C1 compact)','cosine')
        window.setCurrentIndex(max(0,window.findData(s['window'])))
        window.currentIndexChanged.connect(lambda i,w=window:self.change_fbpinn_setting('window',w.itemData(i),refresh=True))
        self.form.addRow('Window function',window)
        sigma=QDoubleSpinBox();sigma.setDecimals(4);sigma.setSingleStep(.01);sigma.setRange(.01,.5);sigma.setKeyboardTracking(False);sigma.setValue(s['window_sigma']);sigma.setObjectName('fbpinn_window_sigma')
        sigma.setEnabled(s['window']=='smooth_sigmoid')
        sigma.valueChanged.connect(lambda value:self.change_fbpinn_setting('window_sigma',value));self.form.addRow('Sigmoid softness σ',sigma)
        multilevel=QCheckBox('Two-level coarse-to-fine hierarchy (Dolean et al.)');multilevel.setChecked(s['multilevel']);multilevel.setObjectName('fbpinn_multilevel')
        multilevel.setEnabled(s['schedule']=='simultaneous')
        multilevel.toggled.connect(lambda value:self.change_fbpinn_setting('multilevel',value));self.form.addRow(multilevel)
        schedule=QComboBox();schedule.setObjectName('fbpinn_schedule')
        schedule.addItem('Simultaneous (all subdomains)','simultaneous')
        schedule.addItem('Progressive active marching','progressive')
        schedule.setCurrentIndex(max(0,schedule.findData(s['schedule'])))
        schedule.currentIndexChanged.connect(lambda i,w=schedule:self.change_fbpinn_setting('schedule',w.itemData(i),refresh=True))
        self.form.addRow('Activation schedule',schedule)
        progressive=s['schedule']=='progressive'
        axis_choice=QComboBox();axis_choice.setObjectName('fbpinn_schedule_axis')
        for code,label in [('auto','Auto (time if present, else first decomposed axis)'),('x','x axis'),('y','y axis'),('z','z axis'),('t','t axis')]:
            axis_choice.addItem(label,code)
        axis_choice.setCurrentIndex(max(0,axis_choice.findData(s['schedule_axis'])))
        axis_choice.setEnabled(progressive)
        axis_choice.currentIndexChanged.connect(lambda i,w=axis_choice:self.change_fbpinn_setting('schedule_axis',w.itemData(i)))
        self.form.addRow('Marching axis',axis_choice)
        active_steps=QSpinBox();active_steps.setRange(1,100000);active_steps.setKeyboardTracking(False);active_steps.setValue(s['active_steps']);active_steps.setObjectName('fbpinn_active_steps')
        active_steps.setEnabled(progressive)
        active_steps.valueChanged.connect(lambda value:self.change_fbpinn_setting('active_steps',value));self.form.addRow('Updates per slice',active_steps)
        freeze=QCheckBox('Freeze completed trailing slices');freeze.setChecked(s['freeze_completed']);freeze.setObjectName('fbpinn_freeze_completed')
        freeze.setEnabled(progressive)
        freeze.toggled.connect(lambda value:self.change_fbpinn_setting('freeze_completed',value));self.form.addRow(freeze)
        button=QPushButton('Subdomain diagnostics…');button.clicked.connect(self.show_fbpinn_summary);self.form.addRow(button)
        counts=active_subdomain_counts(self.config)
        note=QLabel(f'Active grid: {"×".join(map(str,counts))} = {total_subdomains(self.config)} fine subdomains ({total_networks(self.config)} total networks). Up to 64 fine subdomains; built-in domains and mean MSE only.');note.setWordWrap(True);self.form.addRow(note)

    def change_fbpinn_setting(self,key,value,*,refresh=False):
        settings=deepcopy(self.config.fbpinn_settings);settings[key]=value
        if key=='schedule' and value=='progressive' and settings['multilevel']:settings['multilevel']=False
        self.change('fbpinn_settings',settings)
        if refresh:self.selection_changed()

    def show_fbpinn_summary(self):
        summary=self.last_run.model.fbpinn_summary() if self.last_run is not None and self.last_run.model is not None and hasattr(self.last_run.model,'fbpinn_summary') and not self.is_running() else None
        if summary is None:
            state=self.loaded_checkpoint if not self.is_running() else None
            if not state or 'fbpinn' not in state:self.statusBar().showMessage('Train or reopen an FBPINN run first.');return
            payload=state['fbpinn'];sig=payload['signature'];states=payload['subdomain_state']
            text=(f"Step: {state['iter']}\nGrid: {'×'.join(map(str,sig['counts']))} ({', '.join(sig['axes'])})\n"
                  f"Window: {sig['settings']['window']} · overlap w={sig['settings']['overlap']:g} · multilevel={sig['settings']['multilevel']}\n"
                  f"Schedule: {sig['settings']['schedule']}\n"
                  f"Subdomains — active: {states.count(1)}, fixed: {states.count(2)}, inactive: {states.count(0)}")
            QMessageBox.information(self,'FBPINN subdomain diagnostics',text);return
        st=summary['states']
        lines=[
            f"Step: {summary['step']}",
            f"Grid: {'×'.join(map(str,summary['subdomains']))} ({', '.join(summary['axes'])}) = {summary['total_subdomains']} fine subdomains ({summary['total_networks']} networks total)",
            f"Trainable parameters: {summary['trainable_parameters']:,}",
            f"Window: {summary['window']} · overlap w={summary['overlap']:g} · multilevel={summary['multilevel']}",
            f"Schedule: {summary['schedule']}"+(f" (axis {summary['schedule_axis']})" if summary['schedule_axis'] else ''),
            f"Subdomains — active: {st['active']}, fixed: {st['fixed']}, inactive: {st['inactive']}",
        ]
        rows=summary.get('subdomain_residuals',[])
        if rows:
            lines.append('')
            for row in rows[:16]:
                rmse='n/a' if row['pde_rmse'] is None else f"{row['pde_rmse']:.4g}"
                lines.append(f"  Subdomain {tuple(row['multi_index'])} [{row['state']}]: {row['points']} pts · PDE RMSE {rmse}")
            if len(rows)>16:lines.append(f"  … and {len(rows)-16} more subdomains")
        QMessageBox.information(self,'FBPINN subdomain diagnostics','\n'.join(lines))

    def rba_settings_fields(self):
        self.property_section('Residual-based attention')
        for key,label,low,high in [('decay','History decay',0.,.999999),('rate','Attention rate',.00000001,1000.)]:
            widget=QDoubleSpinBox();widget.setDecimals(8);widget.setRange(low,high);widget.setKeyboardTracking(False);widget.setValue(self.config.rba_settings[key]);widget.setObjectName('rba_'+key)
            widget.valueChanged.connect(lambda value,name=key:self.change_rba_setting(name,value));self.form.addRow(label,widget)
        choice=QComboBox();choice.addItem('Zero start (notebook mode 1)','zero');choice.addItem('Normalized first residual (mode 2)','normalized');choice.setCurrentIndex(choice.findData(self.config.rba_settings['initialization']));choice.setObjectName('rba_initialization')
        choice.currentIndexChanged.connect(lambda i,w=choice:self.change_rba_setting('initialization',w.itemData(i)));self.form.addRow('Initialization',choice)
        note=QLabel('Fixed PDE points only. Detached attention weights have no optimizer and do not affect BC/IC terms. The attention rate is separate from Adam learning rate.');note.setWordWrap(True);self.form.addRow(note)

    def change_rba_setting(self,key,value):
        settings=deepcopy(self.config.rba_settings);settings[key]=value;self.change('rba_settings',settings)

    def gpinn_settings_fields(self):
        self.property_section('PDE residual gradients')
        for coordinate in self.config.coordinate_names:
            widget=QDoubleSpinBox();widget.setDecimals(8);widget.setRange(0.,1000000.);widget.setKeyboardTracking(False);widget.setValue(self.config.gpinn_weights[coordinate]);widget.setObjectName('gpinn_weight_'+coordinate)
            widget.valueChanged.connect(lambda value,name=coordinate:self.change_gpinn_weight(name,value));self.form.addRow('Gradient '+coordinate+' weight',widget)
        note=QLabel('Relative to PDE weight; zero disables a direction. Gradient curves are raw MSE before weights. BC/IC losses are unchanged. RAR scores the physical residual.');note.setWordWrap(True);self.form.addRow(note)

    def change_gpinn_weight(self,coordinate,value):
        weights=deepcopy(self.config.gpinn_weights);weights[coordinate]=value;self.change('gpinn_weights',weights)

    def change_network_type(self,kind):
        if self.is_running() or self.scene.locked or kind not in NETWORK_NAMES:return
        node=self.parameter_owner('network_type')
        if node is None or node.settings['parameters']['network_type']==kind:return
        old=deepcopy(node.settings['parameters']);new=dict(old,network_type=kind,network_options={})
        def apply(parameters):
            node.settings['parameters']=deepcopy(parameters);self.config=self.config_for_node(node)
            self.settings_changed();self.selection_changed()
        self.push_edit('Change network architecture',lambda:apply(new),lambda:apply(old))

    def change_network_option(self,key,value,token=None):
        options=deepcopy(self.config.network_options);options[key]=value
        try:network_options(self.config.network_type,options)
        except ValueError as error:self.validation.setText(str(error));return
        self.change('network_options',options,token)

    def change_network_list(self,key,text):
        try:values=[float(value.strip()) for value in text.split(',')]
        except ValueError:self.validation.setText('Enter a comma-separated list of finite numbers.');return
        self.change_network_option(key,values)

    def network_option_fields(self):
        resolved=network_options(self.config.network_type,self.config.network_options)
        for key,spec in OPTION_SCHEMAS[self.config.network_type].items():
            if key=='features' and 'encoding' in resolved and resolved['encoding']!='gaussian':continue
            if key=='frequencies' and resolved.get('encoding')=='gaussian':continue
            value=resolved[key];kind=spec['kind'];token=object()
            if kind=='choice':
                widget=QComboBox();widget.addItems(spec['choices']);widget.setCurrentText(value)
                widget.currentTextChanged.connect(lambda v,k=key:self.change_network_option(k,v))
            elif kind=='bool':
                widget=QCheckBox();widget.setChecked(value)
                widget.toggled.connect(lambda v,k=key,t=token:self.change_network_option(k,v,t))
            elif kind=='text':
                widget=QLineEdit(value);widget.setMinimumWidth(240);widget.setPlaceholderText('Blank: coordinate order; e.g. x; y; x-1; y-1')
                widget.editingFinished.connect(lambda k=key,w=widget:self.change_network_option(k,w.text().strip()))
            elif kind=='list':
                widget=QLineEdit(', '.join(map(str,value)))
                widget.editingFinished.connect(lambda k=key,w=widget:self.change_network_list(k,w.text()))
            else:
                widget=QSpinBox() if kind=='int' else QDoubleSpinBox()
                if kind!='int':widget.setDecimals(6)
                widget.setKeyboardTracking(False);widget.setRange(spec['minimum'],spec['maximum']);widget.setValue(value)
                widget.valueChanged.connect(lambda v,k=key,t=token:self.change_network_option(k,v,t))
            widget.setObjectName('network_option_'+key);self.form.addRow(spec['label'],widget)

    def change_lra_epsilon(self,text):
        try:value=float(text)
        except ValueError:self.validation.setText('Enter a positive gradient floor, for example 1e-12.');return
        if not 0<value<=1:self.validation.setText('Gradient floor must be positive and at most one.');return
        self.change('lra_epsilon',value)

    def change_layers(self,text,edit_token=None):
        try:layers=tuple(int(n.strip()) for n in text.split(','))
        except ValueError:layers=()
        self.change('layers',layers,edit_token)

    def add_parametric_axis(self,name,low,high,default):
        from ..templates.poisson import validate_parametric_axes
        entry={'name':str(name).strip(),'min':float(low),'max':float(high),'default':float(default)}
        updated=validate_parametric_axes(list(self.config.parametric_axes)+[entry])
        self.change('parametric_axes',updated)
        return True

    def remove_parametric_axis(self,name):
        updated=tuple(ax for ax in self.config.parametric_axes if ax['name']!=name)
        if len(updated)==len(self.config.parametric_axes):return False
        self.change('parametric_axes',updated)
        return True

    def prompt_add_parametric_axis(self):
        if self.is_running() or self.scene.locked:return False
        dialog=QDialog(self);dialog.setWindowTitle('Add continuous parametric axis')
        layout=QFormLayout(dialog)
        name_edit=QLineEdit('mu');name_edit.setObjectName('param_dialog_name')
        lo_spin=QDoubleSpinBox();lo_spin.setRange(-1e6,1e6);lo_spin.setDecimals(6);lo_spin.setValue(0.5)
        hi_spin=QDoubleSpinBox();hi_spin.setRange(-1e6,1e6);hi_spin.setDecimals(6);hi_spin.setValue(2.0)
        def_spin=QDoubleSpinBox();def_spin.setRange(-1e6,1e6);def_spin.setDecimals(6);def_spin.setValue(1.0)
        layout.addRow('Parameter symbol',name_edit)
        layout.addRow('Minimum value',lo_spin)
        layout.addRow('Maximum value',hi_spin)
        layout.addRow('Default value',def_spin)
        note=QLabel('Use the symbol in PDE, BC, and Reference expressions (for example: mu * laplace(u) + ...).');note.setWordWrap(True);layout.addRow(note)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addRow(buttons)
        if dialog.exec()!=QDialog.DialogCode.Accepted:return False
        try:return self.add_parametric_axis(name_edit.text(),lo_spin.value(),hi_spin.value(),def_spin.value())
        except ValueError as error:
            QMessageBox.warning(self,'Invalid parametric axis',str(error));return False

    def connection_rejected(self,message):
        self.validation.setText(message)
        self.statusBar().showMessage(message)
        self.log.appendPlainText('Connection: '+message)

    def show_validation_report(self):
        from .validation_report import ValidationReportDialog
        dialog=getattr(self,'validation_report_dialog',None)
        if dialog is None:
            dialog=ValidationReportDialog(self);self.validation_report_dialog=dialog
        self.validate_model();dialog.show();dialog.raise_();return dialog

    def validate_model(self):
        from .validation_report import check_execution,collect_issues
        error=None
        try:
            config,count=check_execution(self)
        except Exception as failure:error=failure
        issues=collect_issues(self,error)
        self.last_validation_issues=issues
        if error is None and any(issue.severity=='Error' for issue in issues):
            error=ValueError(next(issue.message for issue in issues if issue.severity=='Error'))
        dialog=getattr(self,'validation_report_dialog',None)
        if dialog is not None:dialog.set_report(issues,error is None)
        if error is not None:
            messages=[issue.message for issue in issues if issue.severity=='Error'] or [str(error)]
            self.validation.setText(f'{len(messages)} issue(s): '+str(error))
            for message in messages:self.log.appendPlainText('Validation: '+message)
            self.statusBar().showMessage('Model needs attention · Validate opens the issue report')
            return False
        self.config=config
        self.validation.setText(f'Valid PINN graph ({", ".join(self.config.field_names)}). {count} connected output request(s).')
        self.statusBar().showMessage('Valid · PINN graph fields: '+', '.join(self.config.field_names))
        return True

    def set_busy(self,busy):
        if busy:
            for dialog in getattr(self,'sample_point_dialogs',{}).values():
                if isValid(dialog):dialog.clear('A job/editor is active. Refresh after it finishes; live tensors are not read.')
            self.scene.cancel_wire()
            if self.quick_insert is not None:self.quick_insert.reject()
        for control in [self.train_button,self.validate_button,self.library,self.property_scroll]:control.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.new_model_action.setEnabled(not busy);self.add_note_action.setEnabled(not busy)
        self.load_action.setEnabled(not busy);self.heat_action.setEnabled(not busy);self.delete_action.setEnabled(not busy)
        self.flow_action.setEnabled(not busy)
        self.examples_menu.setEnabled(not busy)
        self.recipe_menu.setEnabled(not busy)
        self.open_model_action.setEnabled(not busy);self.save_model_action.setEnabled(not busy);self.save_as_action.setEnabled(not busy)
        self.device_menu.setEnabled(not busy)
        self.job_time_limit_action.setEnabled(not busy)
        self.recent_models_menu.setEnabled(not busy)
        self.scene.locked=busy
        for node in self.scene.nodes():
            node.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable,not busy)
        self.run_action.setEnabled(not busy);self.check_action.setEnabled(not busy)
        self.evaluate_action.setEnabled(not busy)
        self.stop_action.setEnabled(busy)
        self.force_stop_action.setEnabled(busy and ((self.worker is not None and hasattr(self.worker,'force_stop')) or (bool(getattr(getattr(self,'study_execution_dialog',None),'active',False)) or bool(getattr(getattr(self,'resource_probe_dialog',None),'active',False)))))
        self.update_history_actions();self.update_clipboard_actions();self.update_run_actions();self.update_layout_actions()
        if getattr(self,'project_data_dialog',None) is not None:self.project_data_dialog.update_buttons()
        if getattr(self,'dataset_cleanup_dialog',None) is not None:self.dataset_cleanup_dialog.update_buttons()
        if getattr(self,'study_results_dialog',None) is not None:self.study_results_dialog.buttons()
        if getattr(self,'resource_probe_dialog',None) is not None:self.resource_probe_dialog.buttons()

    def show_resource_probe(self):
        from .resource_probe import ResourceProbe
        dialog=getattr(self,'resource_probe_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=ResourceProbe(self);self.resource_probe_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_study_execution(self):
        from .study_execution import StudyExecution
        dialog=getattr(self,'study_execution_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=StudyExecution(self);self.study_execution_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_study_results(self):
        from .study_results import StudyResults
        dialog=getattr(self,'study_results_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=StudyResults(self);self.study_results_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_solution_explorer(self,preferred_id=None,*,dataset=None):
        from .solution_explorer import SolutionExplorerWindow
        win=getattr(self,'solution_explorer_window',None)
        if win is None or not isValid(win):
            win=SolutionExplorerWindow(owner=self);self.solution_explorer_window=win
        else:
            win._clear_close_pending()
        if dataset is not None:
            win.set_dataset(dataset)
        else:
            win.sync_from_owner(preferred_id=preferred_id)
        win.show();win.raise_();return win

    def show_slurm_export(self):
        from .slurm_export import SlurmExport
        dialog=getattr(self,'slurm_export_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=SlurmExport(self);self.slurm_export_dialog=dialog
        dialog.show();dialog.raise_();return dialog

    def show_design_points(self):
        from .design_points import DesignPoints
        dialog=getattr(self,'design_points_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=DesignPoints(self);self.design_points_dialog=dialog
        dialog.watch();dialog.show();dialog.raise_();return dialog

    def show_run_summary(self):
        from .run_summary import RunSummary
        dialog=getattr(self,'run_summary_dialog',None)
        if dialog is None or not isValid(dialog):
            dialog=RunSummary(self);self.run_summary_dialog=dialog
        dialog.refresh();dialog.show();dialog.raise_();return dialog

    def start_training(self,*,checkpoint=None):
        if self.is_running() or not self.validate_model():return False
        self._history_epoch+=1
        self.clear_run_data()
        self._evaluation_model=None;self._evaluation_checkpoint=None;self._evaluation_config=None
        requests=self.scene.output_requests(self.config)
        self.active_output_ids={r.identifier for r in requests}
        self.active_monitors={r.identifier for r in requests if r.kind=='monitor'}
        self.monitor_records={node.identifier:list(enumerate(checkpoint['loss_history'],1))[-node.settings['history_limit']:] if checkpoint is not None else [] for node in self.scene.nodes() if node.identifier in self.active_monitors}
        self.progress_bar.setRange(0,self.config.iterations);self.progress_bar.setValue(0)
        self.set_busy(True)
        self.refresh_result_status('Running')
        self.worker=TrainingWorker(deepcopy(self.config),requests,parent=self,checkpoint=checkpoint,wall_time_seconds=self.job_time_limit_seconds)
        self.worker.progress.connect(self.training_progress)
        self.worker.scale_progress.connect(self.scale_training_progress)
        self.worker.expert_progress.connect(self.expert_training_progress)
        self.worker.sampling_updated.connect(self.sampling_progress)
        self.worker.completed.connect(self.training_completed)
        self.worker.failed.connect(self.training_failed)
        self.worker.finished.connect(self.training_finished)
        self.log.appendPlainText(f'Training {self.config.shape} · {self.config.iterations} '+('attempts' if self.config.method=='dsgnar' else 'updates')+f' · {self.config.device}')
        self.statusBar().showMessage('Preparing samples and network…')
        self.worker.start();self.update_run_actions()
        return True

    def scale_training_progress(self,summary):
        self.log.appendPlainText(f"Scale update {summary['step']}: physical PDE {summary['physical_pde']:.6g}, corrected PDE {summary['corrected_pde']:.6g}, correction RMS {summary['correction_rms']:.6g}")

    def expert_training_progress(self,summary):
        if 'window' in summary:self.log.appendPlainText(f"Time window {summary['window']}/{summary['windows']} · local update {summary['window_step']} · trained through t={summary['trained_time_end']:.6g}" + (' · full-domain outputs held until the last window' if not summary['outputs_ready'] else ''))
        self.log.appendPlainText(f"Expert update {summary['step']}: Adam rate {summary['learning_rate']:.5g}, minimum causal weight {summary['minimum_causal_weight']:.5g}")

    def sampling_progress(self,event):
        from ..components.adaptive_sampling import score_statistics
        label,mean,maximum=score_statistics(event)
        self.log.appendPlainText(f"Sampling at update {event['step']}: {event['points']} PDE collocation rows; candidate mean {label} {mean:.4g}, max {maximum:.4g}")

    def training_progress(self,step,records):
        self.progress_bar.setValue(step)
        indexed=list(zip(range(step-len(records)+1,step+1),records))
        for node in self.scene.nodes():
            if node.identifier in self.active_monitors:
                history=self.monitor_records[node.identifier]
                history.extend(indexed)
                del history[:-node.settings['history_limit']]
                self.output_views.refresh(node)
        self.statusBar().showMessage(f"Training {step}/{self.config.iterations} · loss {records[-1]['total']:.5g}")

    def training_completed(self,result):
        if self.worker is not None and getattr(getattr(self.worker,'transport',None),'terminated',False):
            self.worker.model=None;self.training_failed('Numerical process was force-stopped; the running job was discarded.');return
        self.force_stop_action.setEnabled(False)
        self.result=result
        self._trained_config=deepcopy(result['config'])
        self.refresh_result_status('complete')
        for node in self.scene.nodes():self.output_views.refresh(node)
        self.progress_bar.setRange(0,max(1,self.config.iterations));self.progress_bar.setValue(result['steps'])
        status='Evaluated outputs' if getattr(self.worker,'evaluation_only',False) else 'Stopped' if result['cancelled'] else 'Minimum radius reached' if self.config.method=='dsgnar' and (self.worker.model.dsgnar_summary()['converged'] if self.worker is not None and hasattr(self.worker.model,'dsgnar_summary') else False) else 'Completed'
        message=f"{status} · {result['steps']} {'attempts' if self.config.method=='dsgnar' else 'updates'} · {result['device']}"
        self.statusBar().showMessage(message);self.log.appendPlainText(message)

    def training_failed(self,message):
        self.result=None
        self.refresh_result_status('Failed')
        self.statusBar().showMessage(('Evaluation' if getattr(self.worker,'evaluation_only',False) else 'Training')+' failed · see Messages')
        self.log.appendPlainText(('Evaluation' if getattr(self.worker,'evaluation_only',False) else 'Training')+' failed: '+message)
        self.messages_dock.show();self.messages_dock.raise_()

    def training_finished(self):
        worker=self.worker;self.worker=None
        if getattr(self,'jorvik_process',None) is None and not self.project_workspace.busy:
            self.set_busy(False)
        if worker is not None:
            if self.result is not None:
                previous=self.last_run;self.last_run=worker
                if previous is not None and previous is not worker:previous.model=None;previous.deleteLater()
            else:worker.deleteLater()
        self.update_run_actions()
        if self._closing:QTimer.singleShot(0,self.close)

    def cancel_training(self):
        if bool(getattr(getattr(self,'resource_probe_dialog',None),'active',False)):self.resource_probe_dialog.stop();return
        if bool(getattr(getattr(self,'study_execution_dialog',None),'active',False)):self.study_execution_dialog.stop();return
        if self.worker is not None:
            self.worker.cancel();self.cancel_button.setEnabled(False)
            self.statusBar().showMessage('Stopping after the current update batch… Use Run → Force stop numerical process to discard an unresponsive job.')

    def force_stop_training(self):
        if bool(getattr(getattr(self,'resource_probe_dialog',None),'active',False)):self.resource_probe_dialog.stop(force=True);return
        if bool(getattr(getattr(self,'study_execution_dialog',None),'active',False)):self.study_execution_dialog.stop(force=True);return
        if self.worker is not None and self.result is None and hasattr(self.worker,'force_stop'):
            self.worker.force_stop();self.cancel_button.setEnabled(False)
            self.statusBar().showMessage('Force-stopping numerical process · running job will be discarded')

    def apply_theme(self):
        if not hasattr(self,'scene'):return
        for name,action in getattr(self,'theme_actions',{}).items():
            action.setChecked(name==theme_name())
        c=colors();self.scene.setBackgroundBrush(QColor(c['canvas']))
        for item in self.scene.items():
            if isinstance(item,Node):item.setBrush(QColor(c['base']));item.setPen(QPen(QColor(c['border']),1.5))
            elif isinstance(item,Port):item.setBrush(QColor(c['highlight']));item.setPen(QPen(QColor(c['base']),2))
            elif isinstance(item,Wire):item.setPen(QPen(QColor(c['highlight']),2))
        self.scene.update()
        for widget in self.findChildren(QWidget):widget.update()

    def _resume_close_after_explorer(self):
        explorer=getattr(self,'_closing_explorer_hooked',None)
        self._closing_explorer_hooked=None
        if explorer is not None and isValid(explorer):
            try:explorer.closed.disconnect(self._resume_close_after_explorer)
            except (RuntimeError,TypeError):pass
        if getattr(self,'_closing',False) and isValid(self):
            QTimer.singleShot(0,self.close)

    def closeEvent(self,event):
        if self.is_running():
            self._closing=True;self.cancel_training();event.ignore();return
        explorer=getattr(self,'solution_explorer_window',None)
        if explorer is not None and isValid(explorer) and explorer.is_evaluating():
            if not explorer.close():
                self._closing=True
                if getattr(self,'_closing_explorer_hooked',None) is not explorer:
                    self._closing_explorer_hooked=explorer
                    explorer.closed.connect(self._resume_close_after_explorer)
                event.ignore();return
        if not self.confirm_discard():
            self._closing=False;event.ignore();return
        if getattr(self,'resource_probe_dialog',None) is not None:self.resource_probe_dialog.shutdown_review()
        if getattr(self,'study_execution_dialog',None) is not None:self.study_execution_dialog.shutdown_review()
        if getattr(self,'study_results_dialog',None) is not None:self.study_results_dialog.shutdown()
        if getattr(self,'run_comparison_dialog',None) is not None:self.run_comparison_dialog.shutdown()
        if getattr(self,'history_comparison_dialog',None) is not None:self.history_comparison_dialog.shutdown()
        if getattr(self,'design_points_dialog',None) is not None:self.design_points_dialog.detach()
        self._labels_closing=True
        self.automation_server.shutdown()
        if getattr(self,'validation_report_dialog',None) is not None:self.validation_report_dialog.detach()
        if getattr(self,'project_data_dialog',None) is not None:self.project_data_dialog.detach()
        if explorer is not None and isValid(explorer):
            explorer.close()
        self.project_workspace.close()
        if self.desktop_state is not None:self.desktop_state.close()
        if not getattr(self,'_clipboard_disconnected',False):
            try:QApplication.clipboard().dataChanged.disconnect(self.update_clipboard_actions)
            except (RuntimeError,TypeError):pass
            self._clipboard_disconnected=True
        if not getattr(self,'_selection_disconnected',False):
            self.scene.selectionChanged.disconnect(self.selection_changed)
            self._selection_disconnected=True
        super().closeEvent(event)

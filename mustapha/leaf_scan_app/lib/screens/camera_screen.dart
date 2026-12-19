import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import '../theme/app_colors.dart';
import '../theme/app_text_styles.dart';
import '../widgets/app_icons.dart';
import '../widgets/buttons.dart';
import '../widgets/pushed_header.dart';
import 'analysing_screen.dart';
import 'app_navigation.dart';

/// Camera viewfinder. Matches design/Camera.dc.html.
///
/// Shutter and gallery pick both open [AnalysingScreen] with the photo file.
/// When no camera is available (simulator, denied permission) the preview
/// shows a message and the gallery button still works.
class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  static Route<void> route() => MaterialPageRoute<void>(
    settings: const RouteSettings(name: RouteNames.camera),
    fullscreenDialog: true,
    builder: (_) => const CameraScreen(),
  );

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  final _picker = ImagePicker();
  List<CameraDescription> _cameras = const [];
  CameraController? _controller;
  int _cameraIndex = 0;
  FlashMode _flash = FlashMode.off;
  bool _busy = false;
  String? _unavailableReason;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _setUp();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _controller?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    if (state == AppLifecycleState.inactive) {
      controller.dispose();
      _controller = null;
    } else if (state == AppLifecycleState.resumed) {
      _openCamera(_cameraIndex);
    }
  }

  Future<void> _setUp() async {
    try {
      _cameras = await availableCameras();
    } on CameraException catch (e) {
      _setUnavailable(e.description ?? 'Camera not available');
      return;
    }
    if (_cameras.isEmpty) {
      _setUnavailable('No camera on this device');
      return;
    }
    final back = _cameras.indexWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
    );
    await _openCamera(back < 0 ? 0 : back);
  }

  Future<void> _openCamera(int index) async {
    final old = _controller;
    _controller = null;
    await old?.dispose();
    final controller = CameraController(
      _cameras[index],
      ResolutionPreset.high,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.jpeg,
    );
    try {
      await controller.initialize();
      await controller.setFlashMode(_flash);
    } on CameraException catch (e) {
      _setUnavailable(
        e.code == 'CameraAccessDenied'
            ? 'Camera access was denied. Allow it in system settings.'
            : (e.description ?? 'Camera not available'),
      );
      await controller.dispose();
      return;
    }
    if (!mounted) {
      await controller.dispose();
      return;
    }
    setState(() {
      _cameraIndex = index;
      _controller = controller;
      _unavailableReason = null;
    });
  }

  void _setUnavailable(String reason) {
    if (!mounted) return;
    setState(() => _unavailableReason = reason);
  }

  Future<void> _toggleFlash() async {
    final controller = _controller;
    if (controller == null) return;
    final next = _flash == FlashMode.off ? FlashMode.always : FlashMode.off;
    try {
      await controller.setFlashMode(next);
      setState(() => _flash = next);
    } on CameraException {
      // Some lenses have no flash; keep the current mode.
    }
  }

  Future<void> _switchCamera() async {
    if (_cameras.length < 2 || _busy) return;
    await _openCamera((_cameraIndex + 1) % _cameras.length);
  }

  Future<void> _takePhoto() async {
    final controller = _controller;
    if (controller == null || _busy || !controller.value.isInitialized) return;
    setState(() => _busy = true);
    try {
      final shot = await controller.takePicture();
      if (!mounted) return;
      await Navigator.of(context).push(AnalysingScreen.route(File(shot.path)));
    } on CameraException catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text(e.description ?? 'Could not take the photo.')),
      );
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _pickFromGallery() async {
    if (_busy) return;
    final picked = await _picker.pickImage(source: ImageSource.gallery);
    if (picked == null || !mounted) return;
    await Navigator.of(context).push(AnalysingScreen.route(File(picked.path)));
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    final ready = controller != null && controller.value.isInitialized;
    return Scaffold(
      backgroundColor: AppColors.cameraBackground,
      body: Column(
        children: [
          PushedHeader(
            title: 'Scan a leaf',
            foreground: Colors.white,
            leadingIcon: AppIcon.x,
            leadingLabel: 'Close camera',
            onLeading: () => Navigator.of(context).pop(),
            trailing: Opacity(
              opacity: _flash == FlashMode.off ? 0.55 : 1,
              child: HeaderIconButton(
                icon: AppIcon.zap,
                semanticLabel: _flash == FlashMode.off
                    ? 'Flash off'
                    : 'Flash on',
                color: Colors.white,
                onPressed: ready ? _toggleFlash : null,
              ),
            ),
          ),
          // Preview.
          Expanded(
            child: Container(
              margin: const EdgeInsets.fromLTRB(16, 8, 16, 0),
              decoration: BoxDecoration(
                color: AppColors.cameraSurface,
                borderRadius: BorderRadius.circular(24),
              ),
              clipBehavior: Clip.antiAlias,
              child: Stack(
                children: [
                  if (ready)
                    Positioned.fill(
                      child: _CoverPreview(controller: controller),
                    )
                  else
                    Center(
                      child: Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 32),
                        child: Text(
                          _unavailableReason ?? 'Starting camera',
                          textAlign: TextAlign.center,
                          style: AppText.mono(
                            size: 13,
                            color: AppColors.cameraCaption,
                          ),
                        ),
                      ),
                    ),
                  const Positioned(
                    left: 39,
                    top: 96,
                    child: _FrameGuide(width: 280, height: 320),
                  ),
                  Positioned(
                    left: 16,
                    right: 16,
                    bottom: 20,
                    child: Center(
                      child: Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 16,
                          vertical: 10,
                        ),
                        decoration: BoxDecoration(
                          color: AppColors.cameraBackground,
                          borderRadius: BorderRadius.circular(999),
                        ),
                        child: Text(
                          ready
                              ? 'Fit one leaf inside the frame'
                              : 'Choose a photo from the gallery',
                          style: AppText.sans(
                            size: 15,
                            weight: FontWeight.w500,
                            color: Colors.white,
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          // Controls.
          Padding(
            padding: const EdgeInsets.fromLTRB(36, 28, 36, 44),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                _SideButton(
                  icon: AppIcon.image,
                  label: 'Choose from gallery',
                  onTap: _pickFromGallery,
                ),
                _Shutter(enabled: ready && !_busy, onTap: _takePhoto),
                _SideButton(
                  icon: AppIcon.refresh,
                  label: 'Switch camera',
                  enabled: _cameras.length > 1,
                  onTap: _switchCamera,
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Fills the rounded box with the preview, cropping instead of letterboxing.
class _CoverPreview extends StatelessWidget {
  const _CoverPreview({required this.controller});

  final CameraController controller;

  @override
  Widget build(BuildContext context) {
    // The controller reports the sensor aspect ratio (landscape).
    final ratio = controller.value.aspectRatio;
    return FittedBox(
      fit: BoxFit.cover,
      clipBehavior: Clip.hardEdge,
      child: SizedBox(
        width: 1,
        height: ratio,
        child: CameraPreview(controller),
      ),
    );
  }
}

/// Four 44 px corner brackets, 3 px white stroke, 16 px radius.
class _FrameGuide extends StatelessWidget {
  const _FrameGuide({required this.width, required this.height});

  final double width;
  final double height;

  @override
  Widget build(BuildContext context) {
    const side = BorderSide(color: Colors.white, width: 3);
    const r = Radius.circular(16);
    Widget corner({bool left = false, bool top = false}) => Container(
      width: 44,
      height: 44,
      decoration: BoxDecoration(
        border: Border(
          left: left ? side : BorderSide.none,
          right: left ? BorderSide.none : side,
          top: top ? side : BorderSide.none,
          bottom: top ? BorderSide.none : side,
        ),
        borderRadius: BorderRadius.only(
          topLeft: left && top ? r : Radius.zero,
          topRight: !left && top ? r : Radius.zero,
          bottomLeft: left && !top ? r : Radius.zero,
          bottomRight: !left && !top ? r : Radius.zero,
        ),
      ),
    );
    return IgnorePointer(
      child: SizedBox(
        width: width,
        height: height,
        child: Stack(
          children: [
            Positioned(left: 0, top: 0, child: corner(left: true, top: true)),
            Positioned(right: 0, top: 0, child: corner(top: true)),
            Positioned(left: 0, bottom: 0, child: corner(left: true)),
            Positioned(right: 0, bottom: 0, child: corner()),
          ],
        ),
      ),
    );
  }
}

class _SideButton extends StatelessWidget {
  const _SideButton({
    required this.icon,
    required this.label,
    required this.onTap,
    this.enabled = true,
  });

  final AppIcon icon;
  final String label;
  final VoidCallback onTap;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      enabled: enabled,
      label: label,
      child: Opacity(
        opacity: enabled ? 1 : 0.5,
        child: SizedBox(
          width: 56,
          height: 56,
          child: Material(
            color: AppColors.cameraSurface,
            borderRadius: BorderRadius.circular(16),
            clipBehavior: Clip.antiAlias,
            child: InkWell(
              onTap: enabled ? onTap : null,
              child: Center(child: AppIconWidget(icon, color: Colors.white)),
            ),
          ),
        ),
      ),
    );
  }
}

class _Shutter extends StatelessWidget {
  const _Shutter({required this.onTap, required this.enabled});

  final VoidCallback onTap;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    return Semantics(
      button: true,
      enabled: enabled,
      label: 'Take photo',
      child: GestureDetector(
        onTap: enabled ? onTap : null,
        child: Opacity(
          opacity: enabled ? 1 : 0.5,
          child: Container(
            width: 84,
            height: 84,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              border: Border.all(color: Colors.white, width: 4),
            ),
            child: const Center(
              child: SizedBox(
                width: 64,
                height: 64,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: Colors.white,
                    shape: BoxShape.circle,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import 'leaf_placeholder.dart';

/// The scanned photo at a fixed height, with an optional heatmap PNG laid
/// over it. Falls back to the leaf placeholder when the file is missing.
class ScanPhoto extends StatelessWidget {
  const ScanPhoto({
    super.key,
    required this.path,
    required this.height,
    this.heatmap,
    this.showHeatmap = false,
    this.placeholderIconSize = 72,
  });

  final String path;
  final double height;
  final Uint8List? heatmap;
  final bool showHeatmap;
  final double placeholderIconSize;

  @override
  Widget build(BuildContext context) {
    final file = File(path);
    final hasFile = path.isNotEmpty && file.existsSync();
    return ClipRRect(
      borderRadius: BorderRadius.circular(20),
      child: SizedBox(
        height: height,
        width: double.infinity,
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (hasFile)
              Image.file(
                file,
                fit: BoxFit.cover,
                errorBuilder: (_, _, _) => LeafPlaceholder(
                  height: height,
                  iconSize: placeholderIconSize,
                ),
              )
            else
              LeafPlaceholder(height: height, iconSize: placeholderIconSize),
            if (showHeatmap && heatmap != null)
              Semantics(
                image: true,
                label: 'Heatmap: warm areas show where the model looked',
                child: Image.memory(
                  heatmap!,
                  fit: BoxFit.cover,
                  gaplessPlayback: true,
                ),
              ),
          ],
        ),
      ),
    );
  }
}

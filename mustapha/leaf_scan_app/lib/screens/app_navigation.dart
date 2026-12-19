import 'package:flutter/material.dart';

import '../widgets/bottom_nav.dart';
import 'tab_state.dart';

/// Route names used to find screens in the stack.
abstract final class RouteNames {
  static const camera = 'camera';
  static const analysing = 'analysing';
  static const result = 'result';
  static const uncertain = 'uncertain';
}

/// Pops every pushed screen and shows [tab] in the shell.
void showTab(BuildContext context, AppTab tab) {
  currentTab.value = tab;
  Navigator.of(context).popUntil((r) => r.isFirst);
}

/// Returns to the Camera screen if one is in the stack, otherwise replaces
/// the current screen with a fresh Camera.
void returnToCamera(BuildContext context, Route<void> Function() cameraRoute) {
  final nav = Navigator.of(context);
  var foundCamera = false;
  nav.popUntil((r) {
    if (r.settings.name == RouteNames.camera) {
      foundCamera = true;
      return true;
    }
    return r.isFirst;
  });
  if (!foundCamera) nav.push(cameraRoute());
}

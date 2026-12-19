import 'package:flutter/foundation.dart';

import '../widgets/bottom_nav.dart';

/// Which bottom tab is showing. Pushed screens (Result, Camera) use this to
/// switch the tab underneath them before popping back to the shell.
final ValueNotifier<AppTab> currentTab = ValueNotifier<AppTab>(AppTab.scan);

import 'package:flutter/material.dart';

import '../theme/app_colors.dart';
import '../widgets/bottom_nav.dart';
import 'history_screen.dart';
import 'home_screen.dart';
import 'settings_screen.dart';
import 'tab_state.dart';

/// Bottom-tab shell: Scan (Home), History, Settings.
class RootShell extends StatelessWidget {
  const RootShell({super.key});

  @override
  Widget build(BuildContext context) {
    return ValueListenableBuilder<AppTab>(
      valueListenable: currentTab,
      builder: (context, tab, _) {
        return Scaffold(
          backgroundColor: AppColors.background,
          body: IndexedStack(
            sizing: StackFit.expand,
            index: tab.index,
            children: const [HomeScreen(), HistoryScreen(), SettingsScreen()],
          ),
          bottomNavigationBar: BottomNav(
            current: tab,
            onSelect: (t) => currentTab.value = t,
          ),
        );
      },
    );
  }
}

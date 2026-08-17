import 'package:shared_preferences/shared_preferences.dart';

class ApiConfig {
  ApiConfig._();

  static const String defaultBaseUrl = 'https://umzfpcbi2xl4b6-8891.proxy.runpod.net';
  static String _currentUrl = defaultBaseUrl;

  static String get baseUrl => _currentUrl;

  static Future<void> loadSavedUrl() async {
    _currentUrl = defaultBaseUrl;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.remove('server_url');
    } catch (_) {}
  }

  static Future<void> setCustomUrl(String newUrl) async {
    String cleanUrl = newUrl.trim();
    if (cleanUrl.endsWith('/')) {
      cleanUrl = cleanUrl.substring(0, cleanUrl.length - 1);
    }
    _currentUrl = cleanUrl;
    try {
      final prefs = await SharedPreferences.getInstance();
      await prefs.setString('server_url', _currentUrl);
    } catch (_) {}
  }

  static const String prepareSourcePath = '/prepare-source';
  static const String animateActionVideoPath = '/animate-action-video';
  static const String animateActionImagePath = '/animate-action-image';
  static const String preserveOriginalActionPath = '/preserve-original-action';

  static List<Uri> get prepareUris {
    return [
      Uri.parse('$baseUrl$prepareSourcePath'),
      Uri.parse('http://192.168.0.100:8891$prepareSourcePath'),
      Uri.parse('http://10.0.2.2:8891$prepareSourcePath'),
    ];
  }

  static List<Uri> get apiUris {
    return [
      Uri.parse('$baseUrl$animateActionVideoPath'),
      Uri.parse('http://192.168.0.100:8891$animateActionVideoPath'),
      Uri.parse('http://10.0.2.2:8891$animateActionVideoPath'),
    ];
  }
}

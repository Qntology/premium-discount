# premium.discount Tier 2 웹 브리지 확장

1. Chrome/Edge에서 `chrome://extensions` → 개발자 모드 → **압축해제된 확장 프로그램을 로드**로 이 폴더를 선택합니다.
2. 확장 ID를 복사해 `apps/desktop/native-messaging-host.json`의 `REPLACE_WITH_EXTENSION_ID`에 넣습니다.
3. 같은 파일의 `path`를 실제 실행 파일 절대 경로로 바꿉니다.
4. Windows는 아래 레지스트리에 매니페스트 경로를 등록합니다.
   - Chrome: `HKCU\Software\Google\Chrome\NativeMessagingHosts\com.premium.discount.nav`
   - Edge: `HKCU\Software\Microsoft\Edge\NativeMessagingHosts\com.premium.discount.nav`
   - 기본값(Default)을 매니페스트 JSON의 절대 경로로 지정합니다.
5. 데스크톱 앱은 `--native-messaging` 인자로 실행되면 stdio Native Messaging 호스트로 동작합니다.

전송은 Native Messaging(stdio)만 사용하며 루프백 포트를 열지 않습니다. 로컬 하네스는 `validate_local_socket`으로 루프백만 허용합니다.

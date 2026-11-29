import asyncio
from durian.remote import RemoteClient
from durian.tui_panes import PanesApp
async def main():
 app=PanesApp(RemoteClient.from_config(),session='main')
 async with app.run_test(size=(160,48)) as pilot:
  await pilot.pause(30)
  await app.action_interfaces()
  await pilot.pause(30)
  app.save_screenshot('/tmp/meta_tui_interfaces_raw.svg')
  print('saved live interfaces')
asyncio.run(main())

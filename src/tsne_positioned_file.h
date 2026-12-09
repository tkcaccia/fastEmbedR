// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_POSITIONED_FILE_H
#define FASTEMBEDR_TSNE_POSITIONED_FILE_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

#if defined(_WIN32)
#include <filesystem>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

class TsnePositionedFile {
public:
  TsnePositionedFile(const std::string& path, std::uint64_t expected)
      : size_(expected) {
    if (path.empty() || path.find('\0') != std::string::npos)
      throw std::invalid_argument("Invalid compact t-SNE graph path.");
#if defined(_WIN32)
    const auto name = std::filesystem::u8path(path);
    file_.value = CreateFileW(name.c_str(), GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED, nullptr);
    if (!file_.valid()) windows_error("Cannot open compact t-SNE graph.");
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(file_.value) != FILE_TYPE_DISK)
      throw std::runtime_error("Compact t-SNE graph is not a regular file.");
    if (!GetFileInformationByHandle(file_.value, &info))
      windows_error("Cannot inspect compact t-SNE graph.");
    if (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY |
                                 FILE_ATTRIBUTE_DEVICE))
      throw std::runtime_error("Compact t-SNE graph is not a regular file.");
    const auto extent = (std::uint64_t(info.nFileSizeHigh) << 32) |
      info.nFileSizeLow;
    if (extent != size_ ||
        size_ > std::uint64_t((std::numeric_limits<std::int64_t>::max)()))
      throw std::runtime_error("Compact t-SNE graph file size differs.");
#else
    do {
      file_.value = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    } while (file_.value == -1 && errno == EINTR);
    if (file_.value == -1)
      posix_error("Cannot open compact t-SNE graph.");
    struct stat info{};
    if (::fstat(file_.value, &info) == -1)
      posix_error("Cannot inspect compact t-SNE graph.");
    if (!S_ISREG(info.st_mode))
      throw std::runtime_error("Compact t-SNE graph is not a regular file.");
    if (info.st_size < 0 || std::uint64_t(info.st_size) != size_)
      throw std::runtime_error("Compact t-SNE graph file size differs.");
#endif
  }

  TsnePositionedFile(const TsnePositionedFile&) = delete;
  TsnePositionedFile& operator=(const TsnePositionedFile&) = delete;

  void read_at(std::uint64_t offset, std::uint64_t bytes,
               void* destination) const {
    if (offset > size_ || bytes > size_ - offset ||
        bytes > (std::numeric_limits<std::size_t>::max)() ||
        (bytes && !destination))
      throw std::out_of_range("Compact t-SNE graph read exceeds its extent.");
    if (!bytes) return;
    auto* output = static_cast<unsigned char*>(destination);
#if defined(_WIN32)
    // Each caller owns its completion event and byte range.
    NativeHandle event{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    if (!event.valid())
      windows_error("Cannot create compact t-SNE graph read event.");
#endif
    while (bytes) {
#if defined(_WIN32)
      const auto count = static_cast<DWORD>((std::min)(
        bytes, std::uint64_t((std::numeric_limits<DWORD>::max)())));
      OVERLAPPED request{};
      request.Offset = static_cast<DWORD>(offset);
      request.OffsetHigh = static_cast<DWORD>(offset >> 32);
      request.hEvent = event.value;
      if (!ResetEvent(event.value))
        windows_error("Cannot reset compact t-SNE graph read event.");
      DWORD received = 0;
      if (!ReadFile(file_.value, output, count, &received, &request)) {
        const auto error = GetLastError();
        if (error != ERROR_IO_PENDING) windows_read_error(error);
      }
      if (!GetOverlappedResult(file_.value, &request, &received, TRUE))
        windows_read_error(GetLastError());
#else
      const auto count = static_cast<std::size_t>(std::min(
        bytes, std::uint64_t(std::numeric_limits<ssize_t>::max())));
      ssize_t received;
      do {
        received = ::pread(file_.value, output, count,
                           static_cast<off_t>(offset));
      } while (received == -1 && errno == EINTR);
      if (received == -1)
        posix_error("Cannot read compact t-SNE graph.");
#endif
      if (!received)
        throw std::runtime_error("Compact t-SNE graph read was incomplete.");
      bytes -= static_cast<std::uint64_t>(received);
      offset += static_cast<std::uint64_t>(received);
      output += static_cast<std::size_t>(received);
    }
  }

private:
#if defined(_WIN32)
  struct NativeHandle {
    HANDLE value = INVALID_HANDLE_VALUE;
    bool valid() const { return value && value != INVALID_HANDLE_VALUE; }
    ~NativeHandle() { if (valid()) CloseHandle(value); }
  };

  [[noreturn]] static void windows_error(const char* message) {
    const auto error = static_cast<int>(GetLastError());
    throw std::system_error(error, std::system_category(), message);
  }

  [[noreturn]] static void windows_read_error(DWORD error) {
    if (error == ERROR_HANDLE_EOF)
      throw std::runtime_error("Compact t-SNE graph read was incomplete.");
    throw std::system_error(static_cast<int>(error), std::system_category(),
                            "Cannot read compact t-SNE graph.");
  }
#else
  struct NativeHandle {
    int value = -1;
    ~NativeHandle() { if (value != -1) ::close(value); }
  };

  [[noreturn]] static void posix_error(const char* message) {
    const auto error = errno;
    throw std::system_error(error, std::generic_category(), message);
  }
#endif
  NativeHandle file_;
  const std::uint64_t size_;
};

#endif

# Security Statement

## Running User Recommendations

For security purposes, do not use administrator accounts such as root to run any command. Follow the principle of least privilege.

## File Permission Control

- You are advised to set the umask value of the running system to 0027 or higher on the host machine (including the host) and in containers. In this way, the maximum default permission of new directories is 750, and that of new files is 640.
- You are advised to take permission control and other security measures for sensitive content such as personal privacy data, commercial assets, source files, and various files generated during operator development. For example, for permission control of the project installation directory and public input data files, refer to [A - Recommended Maximum Values for Permission Control of Files/Folders in Each Scenario](#perm-max).
- During operator running, operator compilation files may be cached in the `kernel_meta_*` folder in the running directory to speed up subsequent operator calls. You can control the permissions of the generated files as needed.
- Exercise permission control during installation and use. You are advised to set file permissions by referring to [A - Recommended Maximum Values for Permission Control of Files/Folders in Each Scenario](#perm-max).

## Build Security Statement

When compiling and installing this project from source, you need to compile it yourself. Some intermediate files are generated during compilation. After the compilation is complete, you are advised to properly control the permissions of the intermediate files to ensure file security.

## Running Security Statement

- You are advised to write operator calling scripts based on the resource status of the running environment. If an operator calling script does not match the resource status — for example, the space used to generate input data or benchmark computation results exceeds the memory capacity limit, or the data saved locally by the script exceeds the disk space — errors may occur and the process may exit unexpectedly.
- When an operator runs abnormally, the process exits and error information is printed. Locate the specific error cause based on the error message, for example, by setting operators to run synchronously or viewing log files.
- When operators are invoked through [PyTorch](https://gitcode.com/Ascend/pytorch), running errors may occur due to version mismatch. For details, see the [PyTorch Security Statement](https://gitcode.com/Ascend/pytorch/blob/master/SECURITYNOTE.md).

## Public Network Address Statement

The public network addresses contained in the code of this project are as follows:

|      Type      |                                           Open-source code address                                           |                            File name                             |             Public IP address/public URL address/domain name/email address/compressed file address             |                   Purpose                    |
| :------------: |:------------------------------------------------------------------------------------------:|:----------------------------------------------------------| :---------------------------------------------------------- |:-----------------------------------------|
|  Dependency  | Not involved  | cmake/third_party/makeself-fetch.cmake | <https://gitcode.com/cann-src-third-party/makeself/releases/download/release-2.5.0-patch1.0/makeself-release-2.5.0-patch1.tar.gz> | Download the makeself source code from gitcode as a compilation dependency. |
|  Dependency  | Not involved  | cmake/third_party/json.cmake | <https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/include.zip> | Download the json source code from gitcode as a compilation dependency. |
|  Dependency  | Not involved  | cmake/third_party/gtest.cmake | <https://gitcode.com/cann-src-third-party/googletest/releases/download/v1.14.0/googletest-1.14.0.tar.gz> | Download the googletest source code from gitcode as a compilation dependency. |
|  Dependency  | Not involved  | cmake/third_party/eigen.cmake | <https://gitcode.com/cann-src-third-party/eigen/releases/download/3.4.0/eigen-3.4.0.tar.gz> | Download the eigen source code from gitcode as a compilation dependency. |

---

## Vulnerability Management

[Vulnerability management](https://gitcode.com/cann/community/blob/master/security/security.md)

## Appendix

<a id="perm-max"></a>

### A - Recommended Maximum Values for Permission Control of Files/Folders in Each Scenario

| Type           | Recommended maximum Linux permissions |
| -------------- | ---------------  |
| User home directory                        |   750 (rwxr-x---)            |
| Program files (including script files and library files)       |   550 (r-xr-x---)             |
| Program file directory                      |   550 (r-xr-x---)            |
| Configuration files                          |  640 (rw-r-----)             |
| Configuration file directory                      |   750 (rwxr-x---)            |
| Log files (writing completed or archived)        |   440 (r--r-----)             |
| Log files (being written)                |    640 (rw-r-----)           |
| Log file directory                      |   750 (rwxr-x---)            |
| Debug files                         |  640 (rw-r-----)         |
| Debug file directory                     |   750 (rwxr-x---)  |
| Temporary file directory                      |   750 (rwxr-x---)   |
| Maintenance and upgrade file directory                  |   770 (rwxrwx---)    |
| Service data files                      |   640 (rw-r-----)    |
| Service data file directory                  |   750 (rwxr-x---)      |
| Key component, private key, certificate, and ciphertext file directories    |   700 (rwx—----)      |
| Key components, private keys, certificates, and encrypted ciphertext        | 600 (rw-------)      |
| Encryption/decryption APIs and scripts            |   500 (r-x------)        |
